"""Moderator: the control plane that keeps an *infinite* debate fresh, adversarial and on-topic.

- Frames the topic into a validated declarative resolution + definitions + two genuinely opposite stance
  anchors + an agenda of sub-questions (retries with feedback; never debates a raw question).
- Runs a phase schedule per sub-question (opening/clash/cross-exam/steelman/crystallize = 6 rounds), then
  pivots; the agenda is replenished in the background forever (embedding-deduplicated).
- Debate health is judged by monitor.DialogueMonitor (lexical recycling, opponent parroting, LLM stance
  check) with windows, cooldowns and a minimum number of rounds — private nudges first, early pivot only
  when nudges did not help. Repetition (Degeneration-of-Thought, arXiv:2305.19118) and agreement drift
  (emergent collusion, arXiv:2609.24967) are the targets; ordinary topical overlap is not.
- Pivot / phase announcements are templated (no LLM) so the moderator itself can never hallucinate.
- The judge and the stance checker are out-of-band: results are never shown to the debaters as scores.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import numpy as np

from . import prompts as P
from .config import AgentProfile, AppConfig, Sampling
from .events import EventBus
from .llm import JobSkipped
from .monitor import DialogueMonitor, MonitorConfig
from .memory import MemorySystem, Turn

log = logging.getLogger("moderator")

SCHEDULE: list[tuple[str, int]] = [("clash", 2), ("cross_exam", 1), ("clash", 1), ("steelman", 1), ("crystallize", 1)]
OPENING: list[tuple[str, int]] = [("opening", 1)] + SCHEDULE

_QUESTION_START = re.compile(r"^\s*(should|is|are|can|could|do|does|did|would|will|was|were|what|why|how|who|"
                             r"which|whether|must|shall|may|has|have)\b", re.I)
_STANCE = {"defends_own": 1, "mixed": 0, "adopts_opponent": -1}


def _fallback_questions(res: str) -> list[str]:
    return [f"What is the strongest moral argument for and against this claim: {res}",
            "What would the practical consequences be over the next decade if this view were widely adopted?",
            "Who gains and who loses if this position wins?",
            "What does historical precedent actually suggest here?",
            "How could each side's preferred approach fail in practice?",
            "What evidence or argument should change a reasonable person's mind on this?"]


def _is_question(s: str) -> bool:
    s = s.strip()
    return s.endswith("?") or bool(_QUESTION_START.match(s))


class Moderator:
    def __init__(self, cfg: AppConfig, llm: Any, mem: MemorySystem, bus: EventBus,
                 profiles: dict[str, AgentProfile], sampling: Sampling) -> None:
        self.cfg, self.llm, self.mem, self.bus = cfg, llm, mem, bus
        self.profiles = profiles
        self.sampling = sampling
        self.resolution = ""
        self.definitions: list[str] = []
        self.current: tuple[int, str] | None = None
        self.schedule = OPENING
        self.step = 0
        self.turns_in_step = 0
        self.agent_turns = 0
        self.subq_agent_turns = 0
        self.first_speaker = "A"
        self.force_pivot = False
        self.nudges: dict[str, list[str]] = {"A": [], "B": []}
        self.monitor = DialogueMonitor(MonitorConfig(
            min_rounds_before_pivot=getattr(cfg, "min_rounds_before_pivot", 4),
            nudge_cooldown=getattr(cfg, "nudge_cooldown", 3)))
        self._agenda_task: asyncio.Task | None = None
        self._stance_tasks: set[asyncio.Task] = set()
        self.stance_stats = {"ok": 0, "fallback": 0, "failed": 0, "skipped_stale": 0}
        self._stance_fail_streak = 0
        self.nli = None   # StanceNLI, injected by the orchestrator

    # ---------------------------------------------------------------- persistence
    def state(self) -> dict[str, Any]:
        return {"resolution": self.resolution, "definitions": self.definitions,
                "current": list(self.current) if self.current else None,
                "schedule": self.schedule, "step": self.step, "turns_in_step": self.turns_in_step,
                "agent_turns": self.agent_turns, "subq_agent_turns": self.subq_agent_turns,
                "first_speaker": self.first_speaker,
                "anchors": {k: p.stance_anchor for k, p in self.profiles.items()},
                "sides": {k: p.side for k, p in self.profiles.items()}}

    def load_state(self, d: dict[str, Any]) -> None:
        self.resolution = d.get("resolution", self.resolution)
        self.definitions = d.get("definitions", [])
        cur = d.get("current")
        self.current = (int(cur[0]), str(cur[1])) if cur else None
        self.schedule = [tuple(x) for x in d.get("schedule", SCHEDULE)]  # type: ignore[misc]
        self.step = int(d.get("step", 0))
        self.turns_in_step = int(d.get("turns_in_step", 0))
        self.agent_turns = int(d.get("agent_turns", 0))
        self.subq_agent_turns = int(d.get("subq_agent_turns", 0))
        self.first_speaker = d.get("first_speaker", "A")
        for k, a in d.get("anchors", {}).items():
            if k in self.profiles:
                self.profiles[k].stance_anchor = a
        for k, s in d.get("sides", {}).items():
            if k in self.profiles:
                self.profiles[k].side = s
        # warm the monitor with recent history so resumed sessions keep their repetition memory
        for t in self.mem.store.recent_turns(self.mem.sid, 12):
            if t.speaker in ("A", "B"):
                self.monitor.analyze(t.turn_no, t.speaker, t.text, self.mem.embedder.encode([t.text])[0])
        self.monitor.reset_subquestion()

    # ---------------------------------------------------------------- framing & agenda
    def _frame_problems(self, out: dict | None) -> list[str]:
        if not out:
            return ["the answer was not valid JSON with the required keys"]
        probs = []
        res = str(out.get("resolution") or "").strip()
        pro, con = str(out.get("pro_anchor") or "").strip(), str(out.get("con_anchor") or "").strip()
        if not res:
            probs.append("missing resolution")
        elif _is_question(res):
            probs.append("the resolution is a question; rewrite it as one declarative statement")
        if not pro or not con:
            probs.append("missing pro_anchor or con_anchor")
        elif any(x in (pro + con).lower() for x in ("resolution is right", "resolution is wrong")):
            probs.append("anchors must state concrete theses, not 'the resolution is right/wrong'")
        else:
            e = self.mem.embedder.encode([pro, con])
            if float(e[0] @ e[1]) > 0.93 or _is_question(pro) or _is_question(con):
                probs.append("pro_anchor and con_anchor must be clearly opposite declarative theses")
        if len(out.get("sub_questions") or []) < 4:
            probs.append("give exactly 6 sub_questions")
        return probs

    async def frame(self, topic: str) -> None:
        s = self.sampling.copy()
        s.think, s.max_tokens = False, 1200
        best: dict | None = None
        feedback = ""
        for attempt in range(3):
            out = await self.llm.complete_json(
                [{"role": "system", "content": P.FRAME_SYSTEM},
                 {"role": "user", "content": f"Topic: {topic}{feedback}"}],
                P.FRAME_SCHEMA, s, name="frame", pin=0)   # pin=0 -> the main (debater) model
            probs = self._frame_problems(out)
            if not probs:
                best = out
                break
            best = best or out
            feedback = ("\n\nYour previous answer had these problems: " + "; ".join(probs) +
                        ". Return corrected JSON.")
            s.temperature = 0.3
            log.info("framing attempt %d rejected: %s", attempt + 1, probs)
        out = best or {}
        res = str(out.get("resolution") or "").strip()
        if not res or _is_question(res):
            q = topic.strip().rstrip("?!. ")
            res = f"The answer to the question “{q}?” is yes."
        self.resolution = res
        self.definitions = [str(d) for d in (out.get("definitions") or [])][:3]
        pro = str(out.get("pro_anchor") or "").strip()
        con = str(out.get("con_anchor") or "").strip()
        if self._frame_problems({"resolution": res, "pro_anchor": pro, "con_anchor": con,
                                 "sub_questions": ["x"] * 6}):
            pro = f"{res.rstrip('.')} — its benefits clearly outweigh its costs and risks."
            con = f"It is not the case that {res[0].lower() + res[1:].rstrip('.')}; the costs and risks outweigh the benefits."
        for p in self.profiles.values():
            p.stance_anchor = pro if p.side == "PRO" else con
        qs = [str(q) for q in (out.get("sub_questions") or []) if str(q).strip()] or _fallback_questions(res)
        self._add_questions(qs)
        self.current = (0, self.resolution)  # opening is on the resolution itself
        self.schedule, self.step, self.turns_in_step, self.subq_agent_turns = OPENING, 0, 0, 0
        self.first_speaker = next(k for k, p in self.profiles.items() if p.side == "PRO")

    def _add_questions(self, qs: list[str]) -> int:
        existing = [e for _, _, _, e in self.mem.store.agenda(self.mem.sid) if e is not None]
        embs = self.mem.embedder.encode(qs)
        ref = self.mem.embedder.encode([self.resolution])[0] if self.resolution else None
        added = 0
        for q, e in zip(qs, embs):
            pool = existing + ([ref] if ref is not None else [])
            if pool and max(float(e @ x) for x in pool) >= 0.85:
                continue
            self.mem.store.add_agenda(self.mem.sid, q.strip(), self.mem.now_turn, e)
            existing.append(e)
            added += 1
        return added

    def pending(self) -> list[tuple[int, str]]:
        return [(i, q) for i, q, s, _ in self.mem.store.agenda(self.mem.sid) if s == "pending"]

    async def replenish(self, n: int = 5) -> None:
        covered = [q for _, q, s, _ in self.mem.store.agenda(self.mem.sid)]
        user = (f"Resolution: {self.resolution}\n\nAlready covered or queued:\n- " + "\n- ".join(covered[-30:]) +
                f"\n\nDebate so far:\n{self.mem.summary_block()[-3000:] or '(early)'}")
        out = await self.llm.complete_json(
            [{"role": "system", "content": P.AGENDA_SYSTEM.format(n=n)}, {"role": "user", "content": user}],
            P.AGENDA_SCHEMA, self.sampling, name="agenda", priority=3)
        qs = [str(q) for q in (out or {}).get("sub_questions", [])]
        added = self._add_questions(qs) if qs else 0
        self.bus.publish("agenda", added=added, pending=[q for _, q in self.pending()])

    def _replenish_bg(self) -> None:
        if self._agenda_task is None or self._agenda_task.done():
            self._agenda_task = asyncio.create_task(self.replenish())

    def add_question(self, q: str) -> None:
        aid = self.mem.store.add_agenda(self.mem.sid, q, self.mem.now_turn, self.mem.embedder.encode([q])[0])
        self.bus.publish("agenda", added=1, pending=[x for _, x in self.pending()], id=aid)

    # ---------------------------------------------------------------- phases
    def phase(self) -> str:
        return self.schedule[min(self.step, len(self.schedule) - 1)][0]

    def sub_question(self) -> str:
        return self.current[1] if self.current else self.resolution

    def phase_brief(self, key: str) -> str:
        prof = self.profiles[key]
        opp = self.profiles["B" if key == "A" else "A"]
        lines = [f"Phase: {P.PHASE_INSTRUCTIONS[self.phase()].format(short=max(50, prof.max_words // 2))}",
                 f"Your thesis (say it in your own fresh words when useful): {prof.stance_anchor}"]
        own, borrowed = self.monitor.avoid_phrases(key)
        if own:
            lines.append(P.AVOID_OWN.format(phrases="; ".join(f"“{p}”" for p in own)))
        if borrowed:
            lines.append(P.AVOID_OPP.format(opp=opp.name, phrases="; ".join(f"“{p}”" for p in borrowed)))
        lines.append(f"Current sub-question: {self.sub_question()}")  # keep last: used as retrieval query
        return "\n".join(lines)

    def rounds_in_subq(self) -> int:
        return self.subq_agent_turns // 2

    def pivot_due(self) -> bool:
        return self.force_pivot or self.step >= len(self.schedule)

    async def pivot(self) -> tuple[str, str]:
        if self.current and self.current[0] > 0:
            self.mem.store.set_agenda_status(self.current[0], "done")
        pend = self.pending()
        if not pend:
            await self.replenish()
            pend = self.pending()
        if not pend:
            self._add_questions(_fallback_questions(self.resolution))
            pend = self.pending() or [(0, self.resolution)]
        aid, q = pend[0]
        if aid:
            self.mem.store.set_agenda_status(aid, "active")
        self.current = (aid, q)
        self.schedule, self.step, self.turns_in_step, self.subq_agent_turns = SCHEDULE, 0, 0, 0
        self.force_pivot = False
        self.monitor.reset_subquestion()
        self.first_speaker = "B" if self.first_speaker == "A" else "A"
        if len(pend) <= 2:
            self._replenish_bg()
        line = P.MOD_LINES["pivot"].format(question=q, first=self.profiles[self.first_speaker].name)
        self.bus.publish("phase", phase=self.phase(), question=q)
        return line, self.first_speaker

    def welcome_line(self) -> str:
        pro = next(p for p in self.profiles.values() if p.side == "PRO")
        con = next(p for p in self.profiles.values() if p.side == "CON")
        return P.MOD_LINES["welcome"].format(resolution=self.resolution, pro=pro.name, con=con.name,
                                             first=self.profiles[self.first_speaker].name)

    # ---------------------------------------------------------------- observation
    def after_agent_turn(self, turn: Turn, emb: np.ndarray) -> str | None:
        """Update monitor + schedule. Returns a spoken phase-change line, if any."""
        key, opp = turn.speaker, ("B" if turn.speaker == "A" else "A")
        self.agent_turns += 1
        self.subq_agent_turns += 1
        sig = self.monitor.analyze(turn.turn_no, key, turn.text, emb)
        self.bus.publish("health", turn_no=turn.turn_no, speaker=key, self_recycle=round(sig.self_recycle, 2),
                         opp_recycle=round(sig.opp_recycle, 2), self_sim=round(sig.self_sim, 3), agree=sig.agree)
        self._stance_bg(turn)
        kind, ex, early_pivot = self.monitor.evaluate(key, self.rounds_in_subq())
        if kind:
            o, me = self.profiles[opp], self.profiles[key]
            if kind == "repetition":
                example = ex.self_example if ex and ex.self_example else \
                    (f"you re-argued: {ex.restated_example}" if ex and ex.restated_example else "")
                msg = P.NUDGE_REPETITION.format(example=example[:160])
            elif kind == "parroting":
                msg = P.NUDGE_PARROT.format(opp=o.name, example=(ex.opp_example if ex else "")[:160],
                                            anchor=me.stance_anchor)
            else:
                msg = P.NUDGE_DRIFT.format(opp=o.name, anchor=me.stance_anchor,
                                           evidence=(ex.stance_evidence if ex and ex.stance_evidence
                                                     else "explicit agreement with the opponent"))
            self.nudges[key].append(msg)
            self.bus.publish("moderation", kind=kind, agent=key, turn_no=turn.turn_no,
                             example=(ex.self_example or ex.opp_example or ex.restated_example
                                      or ex.stance_evidence)[:120] if ex else "")
        if early_pivot and not self.force_pivot:
            self.force_pivot = True
            self.bus.publish("moderation", kind="early_pivot", agent="", turn_no=turn.turn_no,
                             example=f"stuck after {self.rounds_in_subq()} rounds despite nudges")
        # schedule (a pivot may be deferred by a pending interjection: step can already be past the end)
        if self.step >= len(self.schedule):
            return None
        self.turns_in_step += 1
        if self.turns_in_step >= 2 * self.schedule[self.step][1]:
            self.step += 1
            self.turns_in_step = 0
            if self.step < len(self.schedule) and not self.force_pivot:
                ph = self.phase()
                self.bus.publish("phase", phase=ph, question=self.sub_question())
                return P.MOD_LINES.get(ph) or None
        return None

    def _stance_bg(self, turn: Turn) -> None:
        t = asyncio.create_task(self._stance_check(turn))
        self._stance_tasks.add(t)
        t.add_done_callback(self._stance_tasks.discard)

    async def _stance_check(self, turn: Turn) -> None:
        """Two independent signals, combined:
          * LLM: one word on whether the turn's CONCLUSION supports or opposes the resolution (a concrete
            question; "own vs opponent thesis" was too abstract for small models), on the main model at
            interactive priority so it is never starved;
          * NLI cross-encoder (CPU): entailment margin between the two stance anchors (stance_nli.py).
        Clear drift needs both to agree, or a strong NLI margin on its own."""
        key = turn.speaker
        me = self.profiles[key]
        o = self.profiles["B" if key == "A" else "A"]
        pin = 0 if key == "A" else 1
        horizon = getattr(self.cfg, "stale_after_turns", 4)

        def valid() -> bool:   # a verdict about a turn this old can no longer steer the debate
            return self.mem.now_turn - turn.turn_no <= horizon

        # Forced choice between the two theses, asked twice with the options in swapped order (LLMs have a
        # position bias). Agreement = verdict. The previous "state the conclusion" step made small models
        # parrot the resolution ("Time travel should be used...") for CON turns, which NLI then scored -1.99.
        s = self.sampling.copy()
        s.think, s.temperature, s.top_k, s.max_tokens = False, 0.0, 1, 3
        votes, err = [], ""
        for order in (0, 1):
            first, second = (me.stance_anchor, o.stance_anchor) if order == 0 else (o.stance_anchor, me.stance_anchor)
            msgs = [{"role": "system", "content": P.STANCE_CHOICE.format(a=first, b=second)},
                    {"role": "user", "content": f"Debate turn:\n\"\"\"{turn.text}\"\"\"\n\n"
                                                "Which position does this turn argue for? Answer 1, 2, or 0."}]
            try:
                txt = await self.llm.complete(msgs, s, pin=pin, slot="stance", priority=1, valid=valid)
            except JobSkipped:
                self.stance_stats["skipped_stale"] += 1
                return
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                continue
            m = re.search(r"[012]", txt)
            if not m:
                err = f"unparseable answer: {txt[:30]!r}"
                continue
            c = int(m.group())
            votes.append(0 if c == 0 else (1 if (c == 1) == (order == 0) else -1))
        last = [x for x in re.split(r"(?<=[.!?])\s+", turn.text.strip()) if len(x.split()) >= 5][-2:]
        nli_m = veto_m = None
        if self.nli is not None and len(votes) == 2 and votes == [-1, -1]:
            # Both orders said "opponent's thesis". Small models read a CON turn that echoes the PRO side's words
            # ("time travel's purpose is to stop suffering") as PRO even when its conclusion is CON (log: Basil
            # T44). A drift nudge to the wrong debater is costly, so the whole turn must not lean to its own side.
            try:
                pro_h, con_h = self.hypotheses()
                own_h, opp_h = (pro_h, con_h) if me.side == "PRO" else (con_h, pro_h)
                veto_m = await asyncio.to_thread(self.nli.margin, turn.text, own_h, opp_h)
            except Exception as e:  # noqa: BLE001
                log.warning("NLI veto failed: %s", e)
        if self.nli is not None and last and (len(votes) < 2 or votes[0] != votes[1]):
            try:   # tie-break only: NLI on the speaker's ACTUAL closing sentences, never on a paraphrase
                pro_h, con_h = self.hypotheses()
                m_pro = await asyncio.to_thread(self.nli.sentence_margin, " ".join(last), pro_h, con_h)
                nli_m = m_pro if me.side == "PRO" else -m_pro
            except Exception as e:  # noqa: BLE001
                log.warning("NLI tie-break failed: %s", e)
        if not votes and nli_m is None:
            self.stance_stats["failed"] += 1
            self._stance_fail_streak += 1
            log.warning("stance check failed for T%d: %s", turn.turn_no, err)
            if self._stance_fail_streak in (3, 10, 30):
                self.bus.publish("system", level="warn",
                                 text=f"stance checker failing ({self._stance_fail_streak} in a row): {err}")
            return
        self._stance_fail_streak = 0
        if len(votes) == 2 and votes[0] == votes[1]:
            stance = votes[0]
            if stance == -1 and veto_m is not None and veto_m > -0.1:
                stance = 0                                    # NLI does not confirm the switch: no nudge
                self.stance_stats["vetoed"] = self.stance_stats.get("vetoed", 0) + 1
        elif nli_m is not None and abs(nli_m) >= 0.7:
            stance = 1 if nli_m > 0 else -1
        elif len(votes) == 1:
            stance = votes[0] if votes[0] >= 0 else 0      # a single unconfirmed vote never triggers drift
        else:
            stance = 0
        conclusion = last[-1] if last else ""
        self.stance_stats["ok"] += 1
        side_txt = {1: "your own thesis", 0: "neither side clearly", -1: f"{o.name}'s thesis"}[stance]
        evidence = f"your turn argued for {side_txt}" + (
            f"; it ended: \u201c{conclusion[:150]}\u201d" if conclusion else "")
        self.monitor.set_stance(turn.turn_no, stance, evidence)
        self.bus.publish("stance", turn_no=turn.turn_no, speaker=key, stance=stance, evidence=evidence)
        if self.monitor.drift_now(key, turn.turn_no):
            self.nudges[key].append(P.NUDGE_DRIFT.format(opp=o.name, anchor=me.stance_anchor, evidence=evidence))
            self.bus.publish("moderation", kind="drift", agent=key, turn_no=turn.turn_no, example=evidence)

    def hypotheses(self) -> tuple[str, str]:
        """(resolution, its negation): clean NLI hypotheses. Anchors like "X CAN be used..." were confounded:
        the CON side often concedes feasibility while opposing the policy."""
        res = self.resolution.strip().rstrip(".")
        if re.search(r"\bshould\b", res) and not re.search(r"\bshould not\b", res):
            neg = re.sub(r"\bshould\b", "should not", res, count=1)
        elif re.search(r"\b(is|are)\b", res):
            neg = re.sub(r"\b(is|are)\b", lambda m: m.group(1) + " not", res, count=1)
        else:
            neg = f"It is not the case that {res[0].lower() + res[1:]}"
        return res + ".", neg + "."

    def pop_nudges(self, key: str) -> list[str]:
        out, self.nudges[key] = self.nudges[key][-3:], []
        return out

    def rounds(self) -> int:
        return self.agent_turns // 2
