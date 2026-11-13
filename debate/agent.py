"""Debater agent: context assembly (prefix-cache friendly, lost-in-the-middle aware) + streamed speech.

Prompt layout (static -> dynamic, so the MLX engine's per-slot KV prefix cache reuses the system prompt):
  [system: persona/rules/stance — static per agent]
  [recent transcript, verbatim, as alternating user/assistant messages with [T#] headers]
  [final user message: memory block (summary, retrieved records, open challenges, private notes)
   + turn brief (phase, sub-question, nudges, interjection) — critical info at the END of context,
   where small models attend best (Lost in the Middle, arXiv:2307.03172)]
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

from . import prompts as P
from .config import AgentProfile
from .grounding import Grounder, clean_spoken, first_person, to_second_person
from .llm import LLMPool
from .memory import MemorySystem, Turn
from collections import Counter

from .monitor import content_ngrams, near_dup, norm as mnorm, split_sentences

_ABBR = {"e.g.", "i.e.", "dr.", "mr.", "mrs.", "ms.", "vs.", "etc.", "st.", "prof.", "u.s.", "u.k.", "no.", "approx."}
_END = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+")
_COMPLETE = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*\s*(?:\[T\d+\])?\s*$")
_PLAN_LEAK = re.compile(r"^\W*(why (this|it) works|this (reinforces|supports|advances) (the|my) (thesis|side)|"
                        r"(my )?(plan|new move|move type|first answer|optional closing question)\s*[:(])", re.I)


class SentenceStream:
    """Cuts a token stream into sentences so TTS can start speaking after the first sentence."""

    def __init__(self, min_chars: int = 24) -> None:
        self.buf = ""
        self.min_chars = min_chars

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out, start = [], 0
        for m in _END.finditer(self.buf):
            cand = self.buf[start:m.end()].strip()
            words = cand.split()
            if not words or len(cand) < self.min_chars or words[-1].lower() in _ABBR:
                continue
            out.append(cand)
            start = m.end()
        self.buf = self.buf[start:]
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


@dataclass
class SpeechEvent:
    kind: str                     # "think" | "sentence" | "done"
    text: str = ""
    flags: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


class Debater:
    def __init__(self, profile: AgentProfile, opponent: AgentProfile, llm: LLMPool, mem: MemorySystem,
                 grounder: Grounder, pin: int | None) -> None:
        self.p, self.opp, self.llm, self.mem, self.grounder, self.pin = profile, opponent, llm, mem, grounder, pin
        self.resolution = ""
        self.definitions: list[str] = []
        self.last_shown_challenges: list[int] = []
        self.dropped: list[str] = []
        self._overused: set = set()
        self.phase = ""              # set by the orchestrator each turn
        self.reference = ""          # Wikipedia fact sheet (static per session -> prefix cached)
        self.knowledge = None
        self._recent_sents: list[str] = []

    def system_prompt(self) -> str:
        return P.debater_system(self.p, self.opp, self.resolution, self.definitions, self.reference)

    # ---------------------------------------------------------------- context
    def _you(self, text: str) -> str:
        return to_second_person(text, self.p.name)

    def _condensed(self, t: Turn) -> str:
        pts = self.mem.turn_points(t.turn_no, t.speaker)
        if pts:
            return self._you(" / ".join(pts))
        words = t.text.split()
        return self._you(" ".join(words[:28]) + (" …" if len(words) > 28 else ""))

    def _transcript_block(self) -> str:
        """Opponent's latest turn verbatim (needed for clash + exact quoting); every other debater turn —
        including this debater's OWN turns — condensed to its recorded points. Showing an agent its own
        verbatim past turns is what drives self-reinforcing repetition loops (arXiv:2206.02369)."""
        window = self.mem.working.window()
        last_opp = next((t.turn_no for t in reversed(window) if t.speaker not in (self.p.key, "MOD", "USER")), None)
        lines = []
        for t in window:
            who = "YOU" if t.speaker == self.p.key else self.mem.label(t.speaker, t.name)
            if t.speaker in ("MOD", "USER"):
                tag = " (audience question)" if t.kind == "audience" else ""
                lines.append(f"[T{t.turn_no}] {who}{tag}: {t.text}")
            elif t.turn_no == last_opp:
                lines.append(f"[T{t.turn_no}] {who} (verbatim): {t.text}")
            else:
                lines.append(f"[T{t.turn_no}] {who} (condensed — already said, do not repeat): {self._condensed(t)}")
        return "<transcript> (most recent last)\n" + ("\n".join(lines) or "(the debate has just begun)") + \
            "\n</transcript>"

    def dry_context(self, n: int = 12) -> list[str]:
        """Recent debate text that the DRY penalty should stop the speaker from copying. The opponent's
        latest turn is excluded so short exact quotations of it stay possible."""
        turns = self.mem.store.recent_turns(self.mem.sid, n)
        last_opp = next((t.turn_no for t in reversed(turns) if t.speaker not in (self.p.key, "MOD", "USER")), None)
        return [t.text for t in turns if t.speaker in ("A", "B") and t.turn_no != last_opp]

    def _memory_block(self, query: str) -> str:
        parts = []
        summary = self.mem.summary_block()
        if summary:
            parts.append("VERIFIED SUMMARY OF EARLIER ROUNDS (turn citations in parentheses; \"you\" = you):\n"
                         + self._you(summary))
        rec = self.mem.retrieve(query, viewer=self.p.key)
        mine = [m for m in rec if m.speaker == self.p.key]
        theirs = [m for m in rec if m.speaker != self.p.key]
        if theirs:
            parts.append(f"EARLIER POINTS BY {self.opp.name.upper()} (attack the strongest one still open; "
                         "quote only the exact words shown):\n" +
                         "\n".join("- " + self._you(self.mem.render(m, self.p.key)) for m in theirs))
        if mine:
            parts.append("POINTS YOU ALREADY MADE (do NOT repeat them; build on them or move on):\n" +
                         "\n".join("- " + self._you(self.mem.render(m, self.p.key)) for m in mine))
        ch = self.mem.open_challenges(self.p.key)
        self.last_shown_challenges = [m.id for m in ch]
        if ch:
            parts.append(f"CHALLENGES FROM {self.opp.name.upper()} YOU HAVE NOT YET ANSWERED:\n" +
                         "\n".join("- " + self._you(self.mem.render(m, self.p.key)) for m in ch))
        notes = self.mem.strategy_notes(self.p.key)
        if notes:
            parts.append(f"YOUR PRIVATE STRATEGY NOTES (only you can see these):\n" +
                         "\n".join("- " + m.text for m in notes))
        if not parts:
            parts.append("(No earlier records yet — the debate has just begun.)")
        if self.knowledge is not None:
            recent = " ".join(t.text for t in self.mem.working.window())
            refs = [e for e in self.knowledge.references_for(recent) if e.title not in self.reference]
            if refs:
                parts.append(P.REF_BLOCK.format(items="\n".join("- " + e.line() for e in refs)))
        parts.append("Anything not in the transcript or these records was not said, as far as you know.")
        return "\n\n".join(parts)

    def build_messages(self, turn_no: int, brief: str, nudges: list[str], interjection: Turn | None,
                       plan: str = "", spent: str = "") -> list[dict]:
        window = self.mem.working.window()
        last_opp = next((t.text for t in reversed(window) if t.speaker != self.p.key), "")
        query = f"{brief.splitlines()[-1]} {last_opp[-600:]}"
        if interjection is not None:
            query = interjection.text + " " + query
        lines = [self._transcript_block(), f"<memory>\n{self._memory_block(query)}\n</memory>"]
        if spent:
            lines.append(spent)
        lines += ["<turn_brief>", brief]
        if plan:
            lines.append(plan)
        if interjection is not None:
            who = "An audience member" if interjection.speaker == "USER" else "The Moderator"
            lines.append(f"{who} addressed you at [T{interjection.turn_no}]: \"{interjection.text}\" "
                         f"Respond to it directly in your first sentences, then continue the debate.")
        lines += nudges
        lines.append("Quoting: only exact words copied from the transcript or an \"exact words\" record, followed by "
                     "its turn id; otherwise paraphrase without quotation marks. No scare quotes.")
        lines.append(f"Length: {self.p.min_words}-{self.p.max_words} words. Speak only your own words, in fresh phrasing.")
        lines.append("</turn_brief>")
        lines.append(f"Now deliver turn [T{turn_no}] as {self.p.name}.")
        # static system prompt first (prefix-cached), everything dynamic in ONE user message
        return [{"role": "system", "content": self.system_prompt()},
                {"role": "user", "content": "\n\n".join(lines)}]

    # ---------------------------------------------------------------- generation
    def _strip_label(self, s: str) -> str:
        s = re.sub(r"^\s*\[T\d+\]\s*", "", s)
        return re.sub(rf"^\s*(?:{re.escape(self.p.name)}|{self.p.side})\s*(?:\([^)]*\))?\s*:\s*", "", s, flags=re.I)

    async def speak(self, turn_no: int, brief: str, nudges: list[str],
                    interjection: Turn | None, plan: str = "", spent: str = "") -> AsyncIterator[SpeechEvent]:
        msgs = self.build_messages(turn_no, brief, nudges, interjection, plan, spent)
        # last-line anti-copy guarantee: sentences repeating the last 10 turns are never spoken
        self.dropped = []
        # steelman = restating the opponent's case on purpose: only the speaker's OWN past sentences are blocked
        allowed = (self.p.key,) if self.phase == "steelman" else ("A", "B")
        recent = [t for t in self.mem.store.recent_turns(self.mem.sid, 12) if t.speaker in allowed]
        self._recent_sents = [mnorm(x) for t in recent[-10:] for x in split_sentences(t.text, min_words=6)]
        # catch-phrases: a 6-word phrase already used in >= 3 recent turns (e.g. "the Reichstag fire was a
        # catalyst ...", said 10 times) blocks any sentence that carries it, however the rest is reworded
        counts = Counter(g for t in recent for g in content_ngrams(mnorm(t.text), n=5, min_content=4))
        self._overused = {g for g, c in counts.items() if c >= 3}
        dry = self.dry_context() if self.p.sampling.dry_multiplier > 0 else None
        sampling = self.p.sampling.copy()
        hard_cap = int(self.p.max_words * 1.35)
        for attempt in range(2):
            t0 = time.perf_counter()
            ss = SentenceStream()
            words, n_sent, think_chars, first = 0, 0, 0, None
            capped = False
            stream = self.llm.stream_chat(msgs, sampling, pin=self.pin, dry_context=dry)
            try:
                async for kind, chunk in stream:
                    if kind == "think":
                        think_chars += len(chunk)
                        yield SpeechEvent("think", chunk)
                        continue
                    for raw in ss.feed(chunk):
                        ev = self._sentence(raw, n_sent == 0, turn_no)
                        if ev is None:
                            continue
                        n_sent += 1
                        words += len(ev.text.split())
                        first = first or time.perf_counter() - t0
                        yield ev
                        if words >= hard_cap:
                            capped = True
                            break
                    if capped:
                        break
            finally:
                await stream.aclose()  # closes the HTTP stream -> server aborts generation, frees KV
            if not capped:
                for raw in ss.flush():
                    if n_sent > 0 and not _COMPLETE.search(raw):
                        continue  # token budget ran out mid-sentence: never speak a broken fragment
                    if not _COMPLETE.search(raw):
                        raw = raw.rstrip(" ,;:-\u2014") + "."
                    ev = self._sentence(raw, n_sent == 0, turn_no)
                    if ev is not None:
                        n_sent += 1
                        words += len(ev.text.split())
                        first = first or time.perf_counter() - t0
                        yield ev
            if n_sent > 0:
                yield SpeechEvent("done", meta={"latency_first_sentence": round(first or 0, 2),
                                                "total_s": round(time.perf_counter() - t0, 2),
                                                "words": words, "think_chars": think_chars,
                                                "retried": attempt > 0})
                return
            # Thinking consumed the whole budget (or empty answer): retry once without CoT.
            sampling.think = False
            sampling.max_tokens = max(400, self.p.max_words * 3)
            yield SpeechEvent("think", "\n[reasoning budget exhausted — answering directly]\n")
        yield SpeechEvent("done", meta={"empty": True})

    def _sentence(self, raw: str, first: bool, turn_no: int) -> SpeechEvent | None:
        s = clean_spoken(raw)
        if _PLAN_LEAK.match(s):
            return None          # planner meta-text ("Why this works: ...") is never spoken
        if first:
            s = self._strip_label(s)
        s, selfref = first_person(s, self.p.name)
        if not s or not re.search(r"[A-Za-z]", s):
            return None
        res = self.grounder.check(s, self.p.key, turn_no)
        if not res.text:
            return None
        ns = mnorm(res.text)
        if len(ns.split()) >= 6 and (any(near_dup(ns, p) >= 90 for p in self._recent_sents)
                                     or content_ngrams(ns, n=5, min_content=4) & self._overused):
            self.dropped.append(res.text)
            return None
        self._recent_sents.append(ns)       # also blocks repeating a sentence within the same turn
        if selfref:
            res.flags.append("self_reference_fixed")
        return SpeechEvent("sentence", res.text, res.flags,
                           {"bad_cites": res.bad_cites, "bad_memrefs": res.bad_memrefs,
                            "bad_quote": res.bad_quote or res.misattributed, "repaired_from": res.repaired_from})
