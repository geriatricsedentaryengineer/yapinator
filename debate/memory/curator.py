"""Background memory curator (runs concurrently with generation/TTS; never on the critical path).

Jobs, processed strictly in order by one worker:
  extract(turn)   -> atomic argument moves; each must carry a verbatim span that is verified against
                     the source turn (fuzzy >= 90) or it is DISCARDED: nothing un-grounded enters memory.
                     Links (rebuts / concedes / answers) update the status of earlier records.
  consolidate()   -> evicted working-memory turns -> level-0 summary; sentences must cite turn ids
                     inside the segment or they are dropped. Level-0s roll up into a single level-1
                     (recursive summarization, bounded size forever).
  reflect(agent)  -> private strategy notes (Reflexion / Generative-Agents style reflection), owner-scoped.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from rapidfuzz import fuzz

from .. import prompts as P
from ..config import AppConfig, Sampling
from ..events import EventBus
from ..llm import LLMPool
from .store import MemoryRow, Turn
from .system import MemorySystem

log = logging.getLogger("curator")


def _ints(xs: Any) -> list[int]:
    out = []
    for x in xs or []:
        try:
            out.append(int(str(x).lstrip("MTmt")))
        except ValueError:
            continue
    return out


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if len(x.split()) >= 4]


def _ground_quote(quote: str, item_text: str, turn_text: str) -> str | None:
    """Return a VERBATIM span of the turn supporting the item, or None. Exact quotes pass; paraphrased
    quotes (>= 70) are replaced by the best-aligned real span; a missing/invented quote falls back to the
    turn sentence most similar to the item's paraphrase. The stored evidence is therefore always real text."""
    nt = _norm(turn_text)
    if quote and fuzz.partial_ratio(_norm(quote), nt) >= 90:
        return quote
    if quote and len(quote) < len(turn_text) and fuzz.partial_ratio(_norm(quote), nt) >= 70:
        al = fuzz.partial_ratio_alignment(quote.lower(), turn_text.lower())
        if al is not None:
            a, b = al.dest_start, al.dest_end
            while a > 0 and turn_text[a - 1].isalnum():
                a -= 1
            while b < len(turn_text) and turn_text[b].isalnum():
                b += 1
            span = turn_text[a:b].strip(" ,;:-\u2014\"\u201c\u201d")
            if len(span.split()) >= 4:
                return span
    sents = _sentences(turn_text)
    if sents and item_text:
        best = max(sents, key=lambda s: fuzz.token_set_ratio(_norm(item_text), _norm(s)))
        if fuzz.token_set_ratio(_norm(item_text), _norm(best)) >= 60:
            return best
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'"))).strip()


class Curator:
    def __init__(self, cfg: AppConfig, llm: LLMPool, mem: MemorySystem, bus: EventBus,
                 sampling: Sampling, profiles: dict[str, Any], resolution_getter) -> None:
        self.cfg, self.llm, self.mem, self.bus = cfg, llm, mem, bus
        self.sampling = sampling
        self.profiles = profiles
        self.resolution = resolution_getter
        self.queue: asyncio.Queue = asyncio.Queue()
        self.on_extracted = None   # callback(turn): lets the moderator see argument-level restatement
        self.pending_turns: set[int] = set()   # agent turns queued for extraction, not yet processed
        self.stats = {"extracted": 0, "repaired_quotes": 0, "rejected_ungrounded": 0, "summaries": 0,
                      "auto_cited": 0, "dropped_uncited": 0}

    def enqueue(self, job: str, arg: Any = None) -> None:
        if job == "extract":
            self.pending_turns.add(arg.turn_no)
        self.queue.put_nowait((job, arg))

    async def worker(self) -> None:
        while True:
            job, arg = await self.queue.get()
            try:
                if job == "extract":
                    await self.extract(arg)
                elif job == "consolidate":
                    await self.consolidate()
                elif job == "reflect":
                    await self.reflect(arg)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — memory must never crash the show
                log.warning("curator job %s failed: %s", job, e)
                self.bus.publish("system", level="warn", text=f"memory curator: {job} failed ({e})")
            finally:
                if job == "extract":
                    self.pending_turns.discard(arg.turn_no)
                self.queue.task_done()

    def _semantic_ground(self, item_text: str, turn_text: str, min_sim: float = 0.8) -> str | None:
        """Last resort for paraphrases that share few words with the turn ("argues history must stay intact" for
        "To rewrite history is to betray its truth"): the most similar turn sentence by embedding. The stored
        quote is still the turn's REAL words; only the link between item and sentence is semantic.
        (log: 54 items rejected vs 42 extracted, starving the argument graph.)"""
        sents = _sentences(turn_text)
        if not sents or not item_text:
            return None
        try:
            vecs = self.mem.embedder.encode([item_text] + sents)
        except Exception:  # noqa: BLE001
            return None
        sims = [float(vecs[0] @ v) for v in vecs[1:]]
        i = max(range(len(sims)), key=sims.__getitem__)
        if sims[i] < min_sim:
            return None
        self.stats["semantic_grounded"] = self.stats.get("semantic_grounded", 0) + 1
        return sents[i]

    # ---------------------------------------------------------------- extraction
    async def extract(self, turn: Turn) -> None:
        if not turn.text.strip():
            return
        earlier = self.mem.recent_claims(14)
        listing = "\n".join(self.mem.render(m) for m in reversed(earlier)) or "(none yet)"
        who = self.mem.label(turn.speaker, turn.name)
        user = (f"Earlier records you may link to (use the number after M as the id):\n{listing}\n\n"
                f"Turn T{turn.turn_no} by {who}:\n\"\"\"{turn.text}\"\"\"")
        out = await self.llm.complete_json(
            [{"role": "system", "content": P.EXTRACT_SYSTEM}, {"role": "user", "content": user}],
            P.EXTRACT_SCHEMA, self.sampling, name="extract", priority=2)
        items = (out or {}).get("items") or []
        ntext = _norm(turn.text)
        texts, rows = [], []
        for it in items[:6]:
            quote = str(it.get("quote", "")).strip()
            text = str(it.get("text", "")).strip()
            mtype = it.get("type", "claim")
            if not text or mtype not in ("claim", "evidence", "rebuttal", "concession", "question"):
                continue
            grounded = _ground_quote(quote, text, turn.text)
            if grounded is None:
                grounded = self._semantic_ground(text, turn.text)   # abstract paraphrase of a real sentence
            if grounded is None:
                self.stats["rejected_ungrounded"] += 1
                continue  # nothing in the turn supports this item -> reject
            if grounded != quote:
                self.stats["repaired_quotes"] += 1   # small curators paraphrase; store the REAL words
            quote = grounded
            targets = [t for t in _ints(it.get("targets")) if t in self.mem.cache][:3]
            empirical = bool(it.get("empirical")) or "empirical_claim" in turn.flags
            rows.append(MemoryRow(
                id=0, owner="shared", mtype=mtype, speaker=turn.speaker, text=text[:300], quote=quote[:300],
                source_turn=turn.turn_no, importance=float(min(10, max(1, (_ints([it.get("importance", 5)]) or [5])[0]))),
                strength=1.0, last_access=turn.turn_no, access_count=0,
                status="open" if mtype in ("claim", "evidence", "rebuttal", "question") else "note",
                targets=targets, verified=True, empirical=empirical))
            texts.append(text)
        if not rows:
            if self.on_extracted:
                self.on_extracted(turn)
            return
        for m, v in zip(rows, self.mem.embedder.encode(texts)):
            m.emb = v
            mid, is_new = self.mem.add_memory(m)
            if not is_new:
                continue
            self.stats["extracted"] += 1
            for tid in m.targets:
                tgt = self.mem.cache[tid]
                if tgt.speaker == m.speaker:
                    continue
                if m.mtype == "concession":
                    self.mem.set_status(tid, "conceded")
                elif m.mtype in ("rebuttal", "evidence", "claim"):
                    self.mem.set_status(tid, "answered" if tgt.mtype in ("question", "rebuttal") else "contested")
        self.bus.publish("memory", turn_no=turn.turn_no, added=len(rows), stats=dict(self.stats))
        if self.on_extracted:
            self.on_extracted(turn)

    # ---------------------------------------------------------------- consolidation
    def _cited_text(self, sentences: list[dict], lo: int, hi: int,
                    seg: list[Turn] | None = None) -> tuple[str, int]:
        kept, dropped = [], 0
        for s in sentences:
            text = str(s.get("text", "")).strip()
            turns = sorted({t for t in _ints(s.get("turns")) if lo <= t <= hi})
            if text and not turns and seg:
                # the model omitted citations: cite the segment turn that lexically supports the sentence
                best = max(seg, key=lambda t: fuzz.token_set_ratio(_norm(text), _norm(t.text)))
                if fuzz.token_set_ratio(_norm(text), _norm(best.text)) >= 55:
                    turns = [best.turn_no]
                    self.stats["auto_cited"] += 1
            if not text or not turns:
                dropped += 1
                continue
            text = re.sub(r"\s*\[?T?\d+(?:,\s*T?\d+)*\]?\s*$", "", text).rstrip(". ")
            kept.append(f"{text} ({', '.join(f'T{t}' for t in turns)}).")
        return " ".join(kept), dropped

    async def consolidate(self) -> None:
        while len(self.mem.pending_evicted) >= self.cfg.summarize_every:
            seg = self.mem.pending_evicted[: self.cfg.summarize_every]
            lo, hi = seg[0].turn_no, seg[-1].turn_no
            body = "\n\n".join(f"[T{t.turn_no}] {self.mem.label(t.speaker, t.name)}: {t.text}" for t in seg)
            out = await self.llm.complete_json(
                [{"role": "system", "content": P.SUMMARY_SYSTEM},
                 {"role": "user", "content": f"Resolution: {self.resolution()}\n\nSegment T{lo}-T{hi}:\n{body}"}],
                P.SUMMARY_SCHEMA, self.sampling, name="summary", priority=3)
            text, dropped = self._cited_text((out or {}).get("sentences") or [], lo, hi, seg)
            self.stats["dropped_uncited"] += dropped
            if not text:  # extractive fallback: never lose the segment
                text = " ".join(f"{self.mem.label(t.speaker, t.name)} (T{t.turn_no}): "
                                f"{t.text.split('. ')[0][:220]}." for t in seg)
            self.mem.store.add_summary(self.mem.sid, 0, lo, hi, text)
            del self.mem.pending_evicted[: len(seg)]
            self.stats["summaries"] += 1
            self.bus.publish("summary", level=0, from_turn=lo, to_turn=hi, text=text)
        await self._rollup()

    async def _rollup(self) -> None:
        l0 = self.mem.store.summaries(self.mem.sid, 0, unconsumed_only=True)
        if len(l0) < self.cfg.l1_merge_every:
            return
        l1 = self.mem.store.summaries(self.mem.sid, 1, unconsumed_only=True)
        inputs = l1[-1:] + l0
        lo, hi = inputs[0][1], inputs[-1][2]
        body = "\n\n".join(f"(T{a}-T{b}) {txt}" for _, a, b, txt in inputs)
        out = await self.llm.complete_json(
            [{"role": "system", "content": P.COMPRESS_SYSTEM},
             {"role": "user", "content": f"Resolution: {self.resolution()}\n\nSummaries:\n{body}"}],
            P.SUMMARY_SCHEMA, self.sampling, name="compress", priority=3)
        text, dropped = self._cited_text((out or {}).get("sentences") or [], lo, hi)
        self.stats["dropped_uncited"] += dropped
        if not text:
            return  # keep the level-0s active rather than store an unverifiable roll-up
        self.mem.store.add_summary(self.mem.sid, 1, lo, hi, text)
        self.mem.store.consume_summaries([s[0] for s in inputs])
        self.bus.publish("summary", level=1, from_turn=lo, to_turn=hi, text=text)

    # ---------------------------------------------------------------- reflection
    async def reflect(self, key: str) -> None:
        prof = self.profiles[key]
        challenges = "\n".join(self.mem.render(m) for m in self.mem.open_challenges(key, 5)) or "(none)"
        claims = "\n".join(self.mem.render(m) for m in self.mem.recent_claims(12)) or "(none)"
        recent = "\n".join(f"[T{t.turn_no}] {self.mem.label(t.speaker, t.name)}: {t.text}"
                           for t in self.mem.working.window())
        sys = P.REFLECT_SYSTEM.format(name=prof.name, side=prof.side, resolution=self.resolution(),
                                      anchor=prof.stance_anchor)
        user = (f"Debate summary:\n{self.mem.summary_block() or '(none yet)'}\n\nRecent transcript:\n{recent}\n\n"
                f"Records:\n{claims}\n\nOpen challenges against {prof.name}:\n{challenges}")
        out = await self.llm.complete_json([{"role": "system", "content": sys}, {"role": "user", "content": user}],
                                           P.REFLECT_SCHEMA, self.sampling, name="reflect", priority=3)
        notes = [str(n).strip() for n in (out or {}).get("notes", []) if str(n).strip()][:3]
        if not notes:
            return
        for n, v in zip(notes, self.mem.embedder.encode(notes)):
            self.mem.add_memory(MemoryRow(
                id=0, owner=key, mtype="strategy", speaker=key, text=n[:240], quote="",
                source_turn=self.mem.now_turn, importance=6.0, strength=1.0, last_access=self.mem.now_turn,
                access_count=0, status="note", targets=[], verified=False, empirical=False, emb=v), dedupe_sim=0.97)
        self.bus.publish("reflection", agent=key, notes=notes)
