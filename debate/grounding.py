"""Deterministic (non-LLM) fact-checker run on every spoken sentence before it reaches TTS.

- [T#] citations must reference an existing, earlier turn         -> else tag removed + flag
- [M#] memory references must exist and be visible to the speaker -> else tag removed + flag
- quotations are classified before judging them:
    * 1-3 word quotes (terms, scare quotes)                       -> left alone (not an attribution claim)
    * verbatim in the record (fuzzy >= 90)                       -> kept; source [T#] appended if missing;
      but if it is the speaker's OWN words attributed to the opponent -> quote marks removed, flagged
    * close paraphrase (>= 72) of a real line                     -> REPAIRED to the exact source words
    * otherwise                                                   -> quote marks removed; flagged as an
      unverified quotation only if the sentence attributes it to someone (otherwise silent)
- empirical markers (numbers, %, years, 'a study') are flagged so the curator stores them as unverified
Hard flags are fed back to the agent on its next turn (self-correction loop, CoVe-style arXiv:2309.11495)
without adding latency to the current turn."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .memory import MemorySystem, Turn

CITE_RE = re.compile(r"\[\s*T\s*(\d+)\s*\]")
MEMREF_RE = re.compile(r"\[\s*M\s*(\d+)\s*\]")
QUOTE_RE = re.compile(r"[\"\u201c]([^\"\u201c\u201d]{2,400}?)[\"\u201d](\s*\[\s*T\s*\d+\s*\])?")
EMPIRICAL_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent\b)|\b(?:1[5-9]|20)\d{2}\b|\b(?:study|studies|survey|meta-analysis|"
    r"randomi[sz]ed|statistic|statistics)\b|\baccording to\b|\bresearch (?:shows|showed|finds|found)\b", re.I)
# what gets the "(unverified)" mark: statistics and appeals to studies. Bare years are NOT enough: in a history
# debate nearly every sentence has one, and marking them all made the mark meaningless (log: ~70 marks / 57 turns).
# Dated facts are instead checked against Wikipedia by knowledge.py / factcheck.py.
STAT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent\b)|\b(?:study|studies|survey|meta-analysis|randomi[sz]ed|statistic|"
    r"statistics|data shows?|evidence shows?)\b|\baccording to\b|\bresearch (?:shows|showed|finds|found)\b", re.I)
ATTRIB_RE = re.compile(r"\byou(?:'ve| have)?\s+(?:said|say|called|call|claimed|claim|argued|insisted|put it|told|wrote)\b|"
                       r"\byour (?:own )?(?:words|phrase|line|claim|slogan)\b|\bas you (?:said|put it)\b", re.I)

HARD_FLAGS_PREFIX = ("invalid_citation", "invalid_memref", "unverified_quote", "misattributed_quote")
SOFT_FLAGS = {"repaired_quote", "scare_quotes_removed", "empirical_claim", "self_reference_fixed"}
# "date_corrected:..." flags are soft too (the error was fixed before it was spoken)


def _norm(s: str) -> str:
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class CheckResult:
    text: str
    flags: list[str] = field(default_factory=list)
    bad_cites: list[int] = field(default_factory=list)
    bad_memrefs: list[int] = field(default_factory=list)
    bad_quote: bool = False
    misattributed: bool = False
    repaired_from: list[int] = field(default_factory=list)
    empirical: bool = False


class Grounder:
    def __init__(self, mem: MemorySystem, knowledge=None) -> None:
        self.mem = mem
        self.knowledge = knowledge      # WikiKnowledge (optional): cache-only in-line date correction

    def _candidates(self, quote: str, cited: list[int], current_turn: int) -> list[Turn]:
        cands = [t for n in cited if (t := self.mem.get_turn(n)) is not None]
        if not cands:
            seen: set[int] = set()
            for t in list(self.mem.working.turns) + self.mem.store.search_turns(
                    self.mem.sid, quote, limit=10, before=current_turn):
                if t.turn_no not in seen:
                    seen.add(t.turn_no)
                    cands.append(t)
        return [t for t in cands if t.turn_no < current_turn]

    @staticmethod
    def _exact_span(quote: str, text: str) -> str | None:
        """Best-matching verbatim span of `text` for a paraphrased `quote`, snapped to word boundaries."""
        q, t = quote.lower(), text.lower()
        if len(q) >= len(t):
            return None
        al = fuzz.partial_ratio_alignment(q, t)
        if al is None:
            return None
        a, b = al.dest_start, al.dest_end
        while a > 0 and text[a - 1].isalnum():
            a -= 1
        while b < len(text) and text[b].isalnum():
            b += 1
        span = text[a:b]
        # never let a repaired quote run across a sentence / clause boundary (e.g. "...atrocity; if time")
        parts = [p.strip(" ,;:-\u2013\u2014\"\u201c\u201d") for p in
                 re.split(r"(?<=[.;!?])\s+|\s+[\u2013\u2014-]\s+|\u2014", span)]
        parts = [p for p in parts if len(p.split()) >= 3]
        if not parts:
            return None
        span = max(parts, key=lambda p: fuzz.ratio(q, p.lower()))
        return span if 3 <= len(span.split()) <= 40 else None

    def _judge_quote(self, quote: str, cited: list[int], speaker: str, opp_name: str, sentence: str,
                     current_turn: int, res: CheckResult) -> str:
        words = len(quote.split())
        nq = _norm(quote)
        if words <= 3 or len(nq) < 8:
            return f"\u201c{quote}\u201d"                      # term / scare quote: not a claim of attribution
        attributed = bool(cited) or bool(ATTRIB_RE.search(sentence)) or (
            bool(opp_name) and re.search(rf"\b{re.escape(opp_name)}\b", sentence, re.I) is not None)
        best: tuple[float, Turn | None] = (0.0, None)
        for t in self._candidates(quote, cited, current_turn):
            sc = fuzz.partial_ratio(nq, _norm(t.text))
            if sc > best[0]:
                best = (sc, t)
        score, src = best
        claims_opp = bool(ATTRIB_RE.search(sentence)) and not re.search(r"\b(?:i|my|me)\b", sentence[:60], re.I)
        if src is not None and score >= 90:
            if claims_opp and src.speaker == speaker:
                res.misattributed = True                        # own words put in the opponent's mouth
                return quote
            return f"\u201c{quote}\u201d [T{src.turn_no}]" if not cited else f"\u201c{quote}\u201d"
        if src is not None and score >= 72 and words >= 4:
            span = self._exact_span(quote, src.text)
            if span and not (claims_opp and src.speaker == speaker):
                res.repaired_from.append(src.turn_no)
                return f"\u201c{span}\u201d [T{src.turn_no}]"
        if attributed and words >= 5:
            res.bad_quote = True
        else:
            res.flags.append("scare_quotes_removed")
        return quote                                            # keep the words, drop the false verbatim claim

    def check(self, sentence: str, speaker: str, current_turn: int) -> CheckResult:
        res = CheckResult(text=sentence)
        valid: list[int] = []
        opp_key = "B" if speaker == "A" else "A"
        opp_name = self.mem.names.get(opp_key, "")

        def fix_cite(m: re.Match) -> str:
            n = int(m.group(1))
            if 0 < n < current_turn and self.mem.get_turn(n) is not None:
                valid.append(n)
                return f"[T{n}]"
            res.bad_cites.append(n)
            return ""

        text = CITE_RE.sub(fix_cite, sentence)

        def fix_mem(m: re.Match) -> str:
            n = int(m.group(1))
            row = self.mem.cache.get(n)
            if row is not None and (row.owner == "shared" or row.owner == speaker):
                return f"[M{n}]"
            res.bad_memrefs.append(n)
            return ""

        text = MEMREF_RE.sub(fix_mem, text)

        def fix_quote(m: re.Match) -> str:
            q = m.group(1).strip()
            tag = m.group(2) or ""
            local = [int(x) for x in re.findall(r"\d+", tag)] if tag else []
            cited = [n for n in local if n in valid] or ([] if local else valid[:1] if len(valid) == 1 else [])
            out = self._judge_quote(q, cited, speaker, opp_name, text, current_turn, res)
            if tag and "[T" not in out and local and local[0] in valid and (out.startswith("\u201c")):
                out += f" [T{local[0]}]"
            return out

        text = QUOTE_RE.sub(fix_quote, text)
        if self.knowledge is not None:
            text, fixes = self.knowledge.correct_dates(text)
            res.flags += [f"date_corrected:{f}" for f in fixes]
        res.empirical = bool(STAT_RE.search(text))
        res.text = re.sub(r"\s{2,}", " ", text).replace(" ,", ",").replace(" .", ".").strip()
        res.flags += [f"invalid_citation:T{n}" for n in res.bad_cites]
        res.flags += [f"invalid_memref:M{n}" for n in res.bad_memrefs]
        if res.bad_quote:
            res.flags.append("unverified_quote")
        if res.misattributed:
            res.flags.append("misattributed_quote")
        if res.repaired_from:
            res.flags.append("repaired_quote")
        if res.empirical:
            res.flags.append("empirical_claim")
        return res


def is_hard(flag: str) -> bool:
    return flag.startswith(HARD_FLAGS_PREFIX)


_MD = re.compile(r"(\*\*|__|`|^#+\s*|^\s*[-*•]\s+|^\s*\d+[.)]\s+)", re.M)


_META = re.compile(r"\[(?!\s*[TM]\s*\d+\s*\])[^\]]{0,400}\]|\((?:condensed|verbatim)[^)]*\)", re.I)


_DROP_CATS = {"Sk", "So", "Cc", "Cf", "Co", "Cn"}   # stray modifier symbols (e.g. "¸"), emoji, control chars


def sanitize(text: str) -> str:
    text = "".join(ch for ch in unicodedata.normalize("NFC", text)
                   if unicodedata.category(ch) not in _DROP_CATS or ch == "\n")
    return re.sub(r"^[\s,.;:\-\u2013\u2014]+", "", text)


_VERB3 = {"argues": "argue", "claims": "claim", "insists": "insist", "says": "say", "believes": "believe",
          "thinks": "think", "fears": "fear", "concedes": "concede", "maintains": "maintain",
          "suggests": "suggest", "contends": "contend", "holds": "hold", "worries": "worry", "asks": "ask",
          "warns": "warn", "admits": "admit", "grants": "grant", "agrees": "agree", "notes": "note",
          "wants": "want", "is": "am", "has": "have", "does": "do"}


def first_person(text: str, name: str) -> tuple[str, bool]:
    """Repair a debater speaking about itself in the third person ("Basil's analogy", "Basil argues")."""
    if not name or not re.search(rf"\b{re.escape(name)}\b", text):
        return text, False
    n = re.escape(name)
    out = re.sub(rf"\b{n}[\u2019']s\b", "the", text)
    out = re.sub(rf"\b{n}\s+({'|'.join(_VERB3)})\b", lambda m: "I " + _VERB3[m.group(1)], out)
    out = re.sub(r"(^|[.!?]\s+)(the|i)\b", lambda m: m.group(1) + m.group(2).capitalize(), out)
    return out, out != text


def to_second_person(text: str, name: str) -> str:
    """For context shown to a debater: "Basil argues ... Basil's analogy" -> "you argue ... your analogy"."""
    if not name or name not in text:
        return text
    n = re.escape(name)
    out = re.sub(rf"\b{n}[\u2019']s\b", "your", text)
    out = re.sub(rf"\b{n}\s+({'|'.join(_VERB3)})\b",
                 lambda m: "you " + ("are" if m.group(1) == "is" else _VERB3[m.group(1)]), out)
    out = re.sub(rf"\b{n}\b", "you", out)
    return re.sub(r"(^|[.!?:]\s+)(you|your)\b", lambda m: m.group(1) + m.group(2).capitalize(), out)


def clean_spoken(text: str) -> str:
    """Strip markdown, stray symbols and leaked meta-text such as "[Turn T9: ...]" or "(condensed)"."""
    text = sanitize(text)
    text = _META.sub("", text)
    text = _MD.sub("", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def speakable(text: str) -> str:
    """Text sent to TTS: drop citations, expand symbols."""
    text = CITE_RE.sub("", text)
    text = MEMREF_RE.sub("", text)
    text = text.replace("%", " percent").replace("&", " and ").replace(" vs. ", " versus ").replace(" vs ", " versus ")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()
