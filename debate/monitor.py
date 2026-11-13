"""Dialogue-health monitor: decides when the debate is *actually* stuck.

The previous detector compared whole-turn embeddings; two debaters on the same sub-question always score
cosine ~0.85-0.92 with bge, so "convergence" fired on nearly every turn. This monitor uses signals that
separate real pathologies from ordinary topical overlap:

  repetition  = share of a turn's sentences that are near-verbatim copies of the speaker's OWN earlier
                sentences (lexical, rapidfuzz) + very high self-similarity (>= 0.96) as a backstop.
  parroting   = share of sentences copied from the OPPONENT (role collapse / echoing, e.g. T13 <- T12).
  drift       = an independent LLM stance check (NLI-style: defends own thesis / mixed / adopts opponent's),
                plus explicit agreement markers.  (Agreement drift = the collusion failure mode, 2609.24967.)

Decisions are windowed with hysteresis: a pathology must appear in >= 2 of the agent's last 3 turns
before a private nudge, nudges have a cooldown, and an early pivot needs a minimum number of rounds on
the sub-question, a prior nudge that did not help, and >= 4 bad turns in the last 6.
"""
from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from rapidfuzz import fuzz

AGREE_RE = re.compile(r"\b(i agree|you're right|you are right|fair point|good point|i concede|we both agree|"
                      r"common ground|we agree|you've convinced me|you have convinced me|well said|"
                      r"i completely agree|absolutely right)\b", re.I)
_SPLIT = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+")
_CITE = re.compile(r"\[\s*[TM]\s*\d+\s*\]")
_WORD = re.compile(r"[a-z0-9']+")
_STOP = set("""a an the and or but if then than that this those these there their they them it its is are was
were be been being have has had do does did of to in on for with as at by from into about not no so such
what which who whom why how when where can could would should will you your we our i me my he she his her
just also very more most much any some all each one""".split())


def norm(s: str) -> str:
    s = _CITE.sub("", s).lower().replace("’", "'").replace("‘", "'")
    return " ".join(_WORD.findall(s))


def split_sentences(text: str, min_words: int = 5) -> list[str]:
    return [s.strip() for s in _SPLIT.split(_CITE.sub("", text)) if len(s.split()) >= min_words]


def content_ngrams(normed: str, n: int = 6, min_content: int = 3) -> set[tuple[str, ...]]:
    w = normed.split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)
            if sum(x not in _STOP for x in w[i:i + n]) >= min_content}


def near_dup(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    score = fuzz.ratio(a, b)
    if min(len(a), len(b)) >= 40:  # one sentence embedded in a longer one
        score = max(score, fuzz.partial_ratio(a, b) - 4)
    return score


@dataclass
class TurnSignals:
    turn_no: int
    speaker: str
    n_sent: int = 0
    self_recycle: float = 0.0
    opp_recycle: float = 0.0
    self_example: str = ""
    opp_example: str = ""
    self_sim: float = 0.0
    agree: int = 0
    stance: int | None = None        # +1 defends own thesis, 0 mixed, -1 argues the opponent's thesis
    stance_evidence: str = ""
    arg_items: int = 0               # argument-level: items extracted from the turn by the curator
    arg_restated: int = 0            # ... of which re-state an argument this speaker already made
    restated_example: str = ""


@dataclass
class MonitorConfig:
    dup_score: float = 88.0           # rapidfuzz score for a "recycled" sentence
    rep_share: float = 0.34           # >= 1/3 of sentences recycled from self -> repetitive turn
    parrot_share: float = 0.25        # >= 1/4 copied from opponent -> parroting turn
    self_sim_dup: float = 0.96        # embedding backstop for wholesale self-repetition
    severe_share: float = 0.6
    restate_share: float = 0.67       # >= 2/3 of a turn's arguments are re-statements -> repetitive
    nudge_cooldown: int = 3           # own turns between nudges to the same agent
    min_rounds_before_pivot: int = 4
    window: int = 6                   # agent turns considered for early pivot
    bad_turns_for_pivot: int = 4


class DialogueMonitor:
    def __init__(self, mc: MonitorConfig | None = None) -> None:
        self.mc = mc or MonitorConfig()
        self.sents: dict[str, deque] = {"A": deque(maxlen=80), "B": deque(maxlen=80)}   # (turn_no, norm, raw)
        self.embs: dict[str, deque] = {"A": deque(maxlen=3), "B": deque(maxlen=3)}
        self.words: dict[str, deque] = {"A": deque(maxlen=6), "B": deque(maxlen=6)}
        self.hist: dict[str, deque] = {"A": deque(maxlen=3), "B": deque(maxlen=3)}
        self.recent: deque = deque(maxlen=self.mc.window)
        self.by_turn: dict[int, TurnSignals] = {}
        self.own_turns = {"A": 0, "B": 0}
        self.last_nudge = {"A": -99, "B": -99}
        self.last_drift_nudge = {"A": -99, "B": -99}
        self.subq_nudges = 0

    # ---------------------------------------------------------------- per-turn analysis
    def analyze(self, turn_no: int, speaker: str, text: str, emb: np.ndarray) -> TurnSignals:
        opp = "B" if speaker == "A" else "A"
        sig = TurnSignals(turn_no, speaker, agree=len(AGREE_RE.findall(text)))
        sents = split_sentences(text)
        sig.n_sent = len(sents)
        rs, ro = 0, 0
        for s in sents:
            ns = norm(s)
            bs = max((near_dup(ns, p) for _, p, _ in self.sents[speaker]), default=0.0)
            bo = max((near_dup(ns, p) for _, p, _ in self.sents[opp]), default=0.0)
            if bs >= self.mc.dup_score:
                rs += 1
                sig.self_example = sig.self_example or s
            elif bo >= self.mc.dup_score:
                ro += 1
                sig.opp_example = sig.opp_example or s
        if sents:
            sig.self_recycle, sig.opp_recycle = rs / len(sents), ro / len(sents)
        sig.self_sim = max((float(emb @ e) for e in self.embs[speaker]), default=0.0)
        for s in sents:
            self.sents[speaker].append((turn_no, norm(s), s))
        self.embs[speaker].append(emb)
        self.words[speaker].append(norm(text).split())
        self.hist[speaker].append(sig)
        self.recent.append(sig)
        self.by_turn[turn_no] = sig
        self.own_turns[speaker] += 1
        return sig

    def set_restatement(self, turn_no: int, items: int, restated: int, example: str) -> None:
        sig = self.by_turn.get(turn_no)
        if sig is not None:
            sig.arg_items, sig.arg_restated, sig.restated_example = items, restated, example

    def set_stance(self, turn_no: int, stance: int, evidence: str) -> None:
        sig = self.by_turn.get(turn_no)
        if sig is not None:
            sig.stance, sig.stance_evidence = stance, evidence

    # ---------------------------------------------------------------- classification
    def restating(self, s: TurnSignals) -> bool:
        return s.arg_items >= 2 and s.arg_restated / s.arg_items >= self.mc.restate_share

    def repetitive(self, s: TurnSignals) -> bool:
        return (s.self_recycle >= self.mc.rep_share or s.self_sim >= self.mc.self_sim_dup
                or self.restating(s))

    def parroting(self, s: TurnSignals) -> bool:
        return s.opp_recycle >= self.mc.parrot_share

    def drifting(self, s: TurnSignals) -> bool:
        return (s.stance is not None and s.stance < 0) or s.agree >= 2

    def bad(self, s: TurnSignals) -> bool:
        return self.repetitive(s) or self.parroting(s) or self.drifting(s)

    # ---------------------------------------------------------------- decisions
    def evaluate(self, speaker: str, rounds_in_subq: int) -> tuple[str | None, TurnSignals | None, bool]:
        """Returns (nudge_kind | None, example_signal, early_pivot)."""
        h = list(self.hist[speaker])
        latest = h[-1] if h else None
        kind = None
        if latest is not None:
            gap = self.own_turns[speaker] - self.last_nudge[speaker]
            rep = sum(self.repetitive(s) for s in h)
            par = sum(self.parroting(s) for s in h)
            dri = sum(s.agree >= 2 for s in h)   # stance-based drift is handled immediately by drift_now()
            severe = (latest.self_recycle >= self.mc.severe_share or latest.opp_recycle >= self.mc.severe_share)
            if (len(h) >= 2 and gap >= self.mc.nudge_cooldown) or (severe and gap >= 2):
                if par >= 2 or (severe and self.parroting(latest)):
                    kind = "parroting"
                elif rep >= 2 or (severe and self.repetitive(latest)):
                    kind = "repetition"
                elif dri >= 2:
                    kind = "drift"
            if kind:
                self.last_nudge[speaker] = self.own_turns[speaker]
                self.subq_nudges += 1
        bad = sum(self.bad(s) for s in self.recent)
        pivot = (rounds_in_subq >= self.mc.min_rounds_before_pivot and self.subq_nudges >= 1
                 and len(self.recent) >= self.mc.window and bad >= self.mc.bad_turns_for_pivot)
        ex = None
        if kind:
            ex = next((s for s in reversed(h) if (kind == "parroting" and s.opp_example)
                       or (kind == "repetition" and (s.self_example or s.restated_example))
                       or kind == "drift"), latest)
        return kind, ex, pivot

    def drift_now(self, speaker: str, turn_no: int) -> bool:
        """Called as soon as the stance verdict for a turn arrives. Arguing the wrong side is the most damaging
        failure (the debate collapses into agreement), so ONE clear 'adopts_opponent' verdict, or two 'mixed'
        in a row, triggers a correction before the debater's next turn."""
        sig = self.by_turn.get(turn_no)
        if sig is None or sig.stance is None:
            return False
        judged = [s for s in self.hist[speaker] if s.stance is not None]
        strong = sig.stance < 0
        mixed2 = len(judged) >= 2 and judged[-1].stance <= 0 and judged[-2].stance <= 0
        if (strong or mixed2) and self.own_turns[speaker] - self.last_drift_nudge[speaker] >= 2:
            self.last_drift_nudge[speaker] = self.own_turns[speaker]
            self.subq_nudges += 1
            return True
        return False

    def reset_subquestion(self) -> None:
        """New sub-question: windows restart; sentence history is kept (repetition is global)."""
        self.subq_nudges = 0
        self.recent.clear()
        for d in self.hist.values():
            d.clear()

    # ---------------------------------------------------------------- proactive anti-repetition brief
    def avoid_phrases(self, speaker: str, k: int = 4, n: int = 5) -> tuple[list[str], list[str]]:
        """(own overused phrases, opponent catch-phrases already borrowed) as 5-word n-grams."""
        opp = "B" if speaker == "A" else "A"

        def grams(words: list[str]) -> set[tuple[str, ...]]:
            out = set()
            for i in range(len(words) - n + 1):
                g = tuple(words[i:i + n])
                if sum(w not in _STOP for w in g) >= 3:
                    out.add(g)
            return out

        own_turns = [grams(w) for w in self.words[speaker]]
        opp_all = set().union(*[grams(w) for w in self.words[opp]]) if self.words[opp] else set()
        counts = Counter(g for gs in own_turns for g in gs)
        own = [g for g, c in counts.most_common() if c >= 2]
        borrowed = [g for g in (own_turns[-1] if own_turns else set()) if g in opp_all]

        def pick(gs: list[tuple[str, ...]]) -> list[str]:
            chosen: list[tuple[str, ...]] = []
            for g in gs:
                if all(len(set(g) & set(c)) < 3 for c in chosen):
                    chosen.append(g)
                if len(chosen) >= k:
                    break
            return [" ".join(g) for g in chosen]

        return pick(own), pick(sorted(borrowed))
