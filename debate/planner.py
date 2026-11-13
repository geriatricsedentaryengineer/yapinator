"""Plan-then-speak: choose ONE novel, typed argumentative move before each turn.

Why: small models follow a concrete positive instruction ("your new move is the historical case of X")
far better than a negative one ("don't repeat yourself"). Debates degenerate because each turn is
conditioned on the previous ones (Degeneration-of-Thought, arXiv:2305.19118) and because repetition in
context self-reinforces (Xu et al., "Learning to Break the Loop", arXiv:2206.02369). The planner breaks the
loop on three levels:
  1. move-type rotation: the move must be one of the 3 types this debater used least recently
     (diverse reasoning strategies per agent — cf. diverse-method debate, "breaking mental set");
  2. semantic novelty gate: the planned move is embedded and rejected if it is within `novelty_sim` of ANY
     argument already made by either side (argument families in memory) or of this agent's past plans;
  3. spent-argument ledger: arguments re-argued in >= 2 turns are listed to the speaker as spent;
  4. spent-EXAMPLE ledger: a concrete case (named event / year) used in most recent turns by both sides is
     retired. Argument-level novelty is not enough: debaters can produce "new" arguments that all run through
     the same scenario (log: ~50 turns of "expose the Reichstag fire -> prevent the 1938 Anschluss").
Runs at debater priority while the previous turn is still being spoken, so it adds no audible latency.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter, deque
from typing import Any

import numpy as np

from . import prompts as P
from .config import AgentProfile, AppConfig, Sampling
from .memory import MemorySystem, Turn

log = logging.getLogger("planner")
# a concrete case: a capitalised name that is not sentence-initial, or a year
_EXAMPLE = re.compile(r"(?<=[a-z0-9,;:\u2019'] )([A-Z][a-z]{3,}(?:[\s-][A-Z][a-z]+)*)|\b((?:1[0-9]|20)[0-9]{2})s?\b")
_GENERIC = {"jews", "jewish", "europe", "european", "time", "history", "question", "however", "yet", "imagine",
            "consider", "suppose", "even", "this", "that", "what", "when", "then", "there", "they", "their"}


class TurnPlanner:
    def __init__(self, cfg: AppConfig, llm: Any, mem: MemorySystem, profiles: dict[str, AgentProfile]) -> None:
        self.cfg, self.llm, self.mem, self.profiles = cfg, llm, mem, profiles
        self.novelty_sim = getattr(cfg, "novelty_sim", 0.84)
        self.sampling = Sampling(temperature=0.8, top_p=0.95, top_k=40, presence_penalty=0.0,
                                 repetition_penalty=1.0, max_tokens=320, think=False, think_budget=0,
                                 dry_multiplier=0.0)
        self.used_types: dict[str, deque] = {"A": deque(maxlen=16), "B": deque(maxlen=16)}
        self.plan_embs: dict[str, deque] = {"A": deque(maxlen=24), "B": deque(maxlen=24)}
        self.plan_texts: dict[str, deque] = {"A": deque(maxlen=24), "B": deque(maxlen=24)}
        self.nli = None   # StanceNLI, injected by the orchestrator: planned moves must support the planner's side
        self.hyp_fn = None   # () -> (resolution, negation), injected by the orchestrator
        self.rejected_wrong_side = 0
        self.rejected_overused = 0
        self.resolution = ""

    def overused_examples(self, window: int = 8, min_turns: int = 5, limit: int = 5) -> list[str]:
        """Concrete cases (names, years) mentioned in >= min_turns of the last `window` debater turns."""
        turns = [t for t in self.mem.store.recent_turns(self.mem.sid, window * 2) if t.speaker in ("A", "B")]
        turns = turns[-window:]
        if len(turns) < window or len({t.speaker for t in turns}) < 2:
            return []
        exempt = {w.lower() for w in re.findall(r"[A-Za-z]+", self.resolution)} | _GENERIC
        exempt |= {w.lower() for p in self.profiles.values() for w in p.name.split()}
        counts: Counter = Counter()
        shown: dict[str, str] = {}
        for t in turns:
            seen = set()
            for m in _EXAMPLE.finditer(t.text):
                ex = m.group(1) or m.group(2)
                k = ex.lower()
                if all(w in exempt for w in k.split()):
                    continue
                seen.add(k)
                shown.setdefault(k, ex)
            counts.update(seen)
        return [shown[k] for k, n in counts.most_common() if n >= min_turns][:limit]

    def allowed_types(self, key: str, k: int = 3) -> list[str]:
        used = list(self.used_types[key])

        def last_use(t: str) -> int:
            return max((i for i, u in enumerate(used) if u == t), default=-1)
        return sorted(P.MOVE_TYPES, key=last_use)[:k]

    def _closest(self, emb: np.ndarray, key: str) -> tuple[float, str]:
        best, text = 0.0, ""
        for m in self.mem.cache.values():
            if m.owner != "shared" or m.mtype not in ("claim", "evidence", "rebuttal") or m.emb is None:
                continue
            s = float(emb @ m.emb)
            if s > best:
                best, text = s, m.text
        for e, t in zip(self.plan_embs[key], self.plan_texts[key]):
            s = float(emb @ e)
            if s > best:
                best, text = s, t
        return best, text

    def spent_block(self, key: str) -> str:
        opp_key = "B" if key == "A" else "A"
        lines = []
        own = self.mem.spent_arguments(key)
        if own:
            lines.append(P.SPENT_OWN.format(items="\n".join(f"- {t} (argued in {n} turns)" for t, n in own)))
        opp = self.mem.spent_arguments(opp_key)
        if opp:
            lines.append(P.SPENT_OPP.format(opp=self.profiles[opp_key].name,
                                            items="\n".join(f"- {t} (argued in {n} turns)" for t, n in opp)))
        ex = self.overused_examples()
        if ex:
            lines.append(P.SPENT_EXAMPLES.format(items=", ".join(ex)))
        return "\n".join(lines)

    async def plan(self, key: str, phase_brief: str, sub_question: str, resolution: str,
                   last_opp: Turn | None, pin: int | None) -> str:
        """Returns the plan text to inject into the turn brief ('' if planning failed)."""
        me = self.profiles[key]
        self.resolution = resolution
        allowed = self.allowed_types(key)
        overused = self.overused_examples()
        sysmsg = P.PLAN_SYSTEM.format(name=me.name, side=me.side, resolution=resolution, anchor=me.stance_anchor,
                                      allowed=", ".join(f'"{t}" ({P.MOVE_TYPES[t]})' for t in allowed))
        recent = "\n".join(f"[T{t.turn_no}] {self.mem.label(t.speaker, t.name)}: {t.text}"
                           for t in self.mem.working.window()[-4:])
        spent = self.spent_block(key) or "(no spent arguments yet)"
        own_points = "\n".join(f"- {m.text}" for m in sorted(
            (m for m in self.mem.cache.values() if m.speaker == key and m.owner == "shared"
             and m.mtype in ("claim", "evidence")), key=lambda m: -m.id)[:8]) or "(none yet)"
        base_user = (f"Current sub-question: {sub_question}\n{phase_brief.splitlines()[0]}\n\n"
                     f"Recent transcript:\n{recent or '(none)'}\n\n{spent}\n\n"
                     f"{me.name}'s most recent points (do not re-use):\n{own_points}")
        feedback, plan = "", None
        for attempt in range(2):
            try:
                out = await self.llm.complete_json(
                    [{"role": "system", "content": sysmsg}, {"role": "user", "content": base_user + feedback}],
                    P.PLAN_SCHEMA, self.sampling, name="plan", pin=pin, slot=f"plan_{key}", priority=0)
            except Exception as e:  # noqa: BLE001 - planning is an optimisation, never fatal
                log.warning("planner failed: %s", e)
                return ""
            move = str((out or {}).get("new_move", "")).strip()
            if not move:
                feedback = "\n\nYour previous answer had no usable new_move. Return the JSON again."
                continue
            mtype = str(out.get("move_type", "")).strip()
            if mtype not in P.MOVE_TYPES:
                mtype = allowed[0]
                out["move_type"] = mtype
            stale = [e for e in overused if re.search(rf"\b{re.escape(e)}\b", move, re.I)]
            if stale and attempt == 0:
                self.rejected_overused += 1
                feedback = (f"\n\nYour new_move again relies on {', '.join(stale)}, which this debate has used in "
                            f"most recent turns. Build the move on a DIFFERENT concrete case (another period, place, "
                            f"atrocity, or kind of example) or on a principle, and name it specifically.")
                continue
            emb = self.mem.embedder.encode([move])[0]
            sim, clash = self._closest(emb, key)
            plan = (out, emb, move, mtype)
            side = 0.0
            if self.nli is not None:
                try:
                    if self.hyp_fn is not None:
                        pro_h, con_h = self.hyp_fn()
                        m_pro = await asyncio.to_thread(self.nli.margin, move, pro_h, con_h)
                        side = m_pro if me.side == "PRO" else -m_pro
                    else:
                        opp_anchor = self.profiles["B" if key == "A" else "A"].stance_anchor
                        side = await asyncio.to_thread(self.nli.margin, move, me.stance_anchor, opp_anchor)
                except Exception:  # noqa: BLE001
                    side = 0.0
            if side < -0.3:
                self.rejected_wrong_side += 1
                feedback = (f"\n\nYour new_move argues your OPPONENT's side: \u201c{move}\u201d. "
                            f"Propose a move that SUPPORTS {me.name}'s thesis: \u201c{me.stance_anchor}\u201d.")
                plan = None          # never hand a debater the opponent's argument
                continue
            if sim < self.novelty_sim:
                break
            alt = [t for t in allowed if t != mtype] or allowed
            feedback = (f"\n\nYour new_move is essentially an argument already made: “{clash}”. "
                        f"Propose a genuinely different move, preferably of type \"{alt[0]}\", about a different "
                        f"aspect of the sub-question.")
        if plan is None:
            return ""
        out, emb, move, mtype = plan
        self.used_types[key].append(mtype)
        self.plan_embs[key].append(emb)
        self.plan_texts[key].append(move)
        q = str(out.get("question", "")).strip()
        supports = str(out.get("supports", "")).strip() or f"it advances your thesis: {me.stance_anchor}"
        return P.PLAN_BRIEF.format(rebut=str(out.get("rebut", "")).strip() or "your opponent's latest point",
                                   move_label=mtype.replace("_", " "), new_move=move, supports=supports,
                                   question=f"\n- Optional closing question: {q}" if q else "")
