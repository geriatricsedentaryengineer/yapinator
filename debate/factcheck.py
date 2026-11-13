"""Background world-fact checker: search-augmented claim verification.

grounding.py verifies the debate *record* deterministically, and knowledge.py catches wrong dates of events it
can look up. Invented events and organisations ("the 1935 election fraud that cemented Hitler's power", "the
1921 Kalinga Movement") need a real search, and they usually first appear inside hypotheticals ("If we stop the
1935 election fraud..."), which earlier versions skipped.

Pipeline (SAFE, arXiv:2403.18802 / FActScore, arXiv:2305.14251 style):
  1. candidate sentences: any sentence with a year, number, or multi-word proper name, hypotheticals INCLUDED;
  2. claim extraction (LLM): atomic factual claims, including facts presupposed inside hypotheticals/questions,
     each with a verbatim quote (must match the turn, else discarded) and a Wikipedia search query;
  3. retrieval: Wikipedia search -> page summary for each query (HTTP, cached, no GPU);
  4. verification (LLM, reference-only): supported / contradicted / not_mentioned;
       contradicted  -> hard correction (the correction must be grounded in the reference text);
       not_mentioned -> soft "no record found" note for claims naming a specific dated event or organisation;
  5. verdict cache: a claim repeated in later turns is not re-checked; the speaker is re-notified instead.
Offline (no Wikipedia): falls back to model-only checking with double verification (CoVe, arXiv:2309.11495).
Runs at the same priority as memory extraction, and is dropped if more than `stale_after` turns late.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from rapidfuzz import fuzz

from . import prompts as P
from .config import Sampling
from .grounding import EMPIRICAL_RE
from .llm import JobSkipped
from .memory import MemorySystem, Turn
from .monitor import split_sentences

log = logging.getLogger("factcheck")
_PROPER = re.compile(r"\b[A-Z][a-z]+(?:[\s-]+(?:von |van |de |of )?[A-Z][a-z]+)+\b")
_NOT_NAMES = {"I", "The", "If", "But", "Yet", "And", "So", "What", "How", "When", "Can", "Could", "Would", "Even",
              "This", "That", "These", "Those", "Imagine", "Consider", "For", "In", "On", "At", "A", "An", "My"}
_META = re.compile(r"\b(fiction\w*|hypothetical\w*|time[- ]?travel\w*|debate\w*|argument\w*|concern\w*|opinion\w*|"
                   r"speculat\w*|valid|misplaced|complex\w*|theoretical\w*|unclear)\b", re.I)
_SPEC = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})s?\b|\b\d+(?:[.,]\d+)?\b|\b[A-Z][a-zA-Z]+\b")
_YEARISH = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9])s?\b")
_BAD_CORR = re.compile(r"\b(the reference|reference states|the claim|claimed|is incorrect|is wrong)\b", re.I)
_CITE = re.compile(r"\[\s*[TM]\s*\d+\s*\]")
_TT_PROOF = re.compile(r"time[- ]?travel\w*.{0,60}\b(demonstrat|prov|confirm|achiev|validat)\w*|"
                       r"\b(demonstrat|prov|confirm|achiev|validat)\w*.{0,60}time[- ]?travel", re.I)
# counterfactual consequences / questions are not checkable facts: "preventing X in 1933 WOULD have averted Y",
# "might trigger a Soviet-led tyranny", "Could a 1938 tyranny be as destructive?" (log: 6 of 7 'unverified' flags)
_MODAL = re.compile(r"\b(?i:would|wouldn't|might|could|couldn't|can|should|if|unless|suppose\w*|imagine\w*|"
                    r"perhaps|possibly|potentially|risks?|whether|what if|hypothetical\w*|scenario|instead)\b|"
                    r"\b(?:may|will)\b|\?")     # lower-case only: "May 1945", "Will Brandt" are not modals
# single capitalised words that are names when NOT sentence-initial ("the 1938 Anschluss", "in Vienna")
_CAPWORD = re.compile(r"(?<=[a-z0-9,;:\u2019'] )([A-Z][a-z]{3,}(?:[\s-][A-Z][a-z]+)*)")
_TT_EVIDENCE = re.compile(r"\b(experiment|study|studies|research|scientist|physicist|CERN|laboratory|test)\w*", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'"))).strip()


def _specifics(s: str) -> set[str]:
    return {m.lower() for m in _SPEC.findall(s) if m not in _NOT_NAMES}


def has_specifics(text: str, debater_names: list[str]) -> bool:
    if EMPIRICAL_RE.search(text):
        return True
    for m in _PROPER.finditer(text):
        words = m.group(0).split()
        if words[0] not in _NOT_NAMES and not any(n in words for n in debater_names):
            return True
    return False


def candidate_sentences(text: str, names: list[str], limit: int = 5) -> list[str]:
    """Hypotheticals are deliberately included: invented facts hide in their premises."""
    out = [s for s in split_sentences(_CITE.sub("", text), min_words=6) if has_specifics(s, names)]
    return out[:limit]


class FactChecker:
    def __init__(self, llm: Any, mem: MemorySystem, names: list[str], min_confidence: float = 0.85,
                 stale_after: int = 4, knowledge: Any = None) -> None:
        self.llm, self.mem, self.names, self.knowledge = llm, mem, names, knowledge
        self.min_confidence, self.stale_after = min_confidence, stale_after
        self.sampling = Sampling(temperature=0.0, top_p=1.0, top_k=1, presence_penalty=0.0,
                                 repetition_penalty=1.0, max_tokens=420, think=False, think_budget=0,
                                 dry_multiplier=0.0)
        self.verdicts: dict[str, dict[str, str]] = {}      # normalized claim -> finding (or {} = fine)
        self.nli = None   # StanceNLI, injected by the orchestrator: FEVER-style gate for "contradicted"
        self.stats = {"turns_checked": 0, "claims_checked": 0, "contradicted": 0, "unverified": 0,
                      "supported": 0, "cache_hits": 0, "rejected_filters": 0, "rejected_verification": 0,
                      "skipped_stale": 0, "failed": 0, "skipped_counterfactual": 0, "rescued_by_entity_search": 0,
                      "nli_supported": 0}

    # ---------------------------------------------------------------- public
    async def check(self, turn: Turn, speaker_name: str) -> list[dict[str, str]]:
        """Returns findings: {"claim", "correction", "kind": "contradicted" | "unverified", "title"}."""
        sents = candidate_sentences(turn.text, self.names)
        if not sents:
            return []

        def valid() -> bool:
            return self.mem.now_turn - turn.turn_no <= self.stale_after

        self.stats["turns_checked"] += 1
        pin = 0 if turn.speaker == "A" else 1
        try:
            if self.knowledge is not None and self.knowledge.available():
                found = await self._check_with_search(turn, sents, speaker_name, pin, valid)
            else:
                found = await self._check_model_only(sents, speaker_name, pin, valid)
        except JobSkipped:
            self.stats["skipped_stale"] += 1
            return []
        except Exception as e:  # noqa: BLE001 - fact-checking must never break the debate
            self.stats["failed"] += 1
            log.warning("fact check failed for T%d: %s", turn.turn_no, e)
            return []
        for f in found:
            if f["kind"] == "contradicted":
                self.mem.mark_disputed(turn.turn_no, f["claim"], f["correction"])
        return found

    # ---------------------------------------------------------------- search-augmented path
    async def _check_with_search(self, turn: Turn, sents: list[str], speaker: str, pin: int,
                                 valid) -> list[dict[str, str]]:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
        s = self.sampling.copy()
        out = await self.llm.complete_json(
            [{"role": "system", "content": P.CLAIMS_SYSTEM},
             {"role": "user", "content": f"Sentences spoken by {speaker}:\n{numbered}"}],
            P.CLAIMS_SCHEMA, s, name="claims", pin=pin, slot="factcheck", priority=2, valid=valid)
        found: list[dict[str, str]] = []
        nt = _norm(turn.text)
        queries = {str(c.get("query", "")).strip() for c in (out or {}).get("claims") or [] if isinstance(c, dict)}
        if queries - {""}:      # prefetch all searches concurrently (HTTP), so the GPU-bound verifies run back to back
            await asyncio.gather(*(self.knowledge.search(q) for q in queries if q), return_exceptions=True)
        for c in (out or {}).get("claims") or []:
            if not isinstance(c, dict):
                continue
            claim = str(c.get("claim", "")).strip()
            quote = str(c.get("quote", "")).strip().strip("\"“”")
            query = str(c.get("query", "")).strip()
            if not claim or not query or len(quote.split()) < 3 or fuzz.partial_ratio(_norm(quote), nt) < 85:
                self.stats["rejected_filters"] += 1          # claim not actually in the turn
                continue
            if not (_specifics(claim) & _specifics(quote)):
                self.stats["rejected_filters"] += 1          # quote does not carry the claim's specifics
                continue
            if _MODAL.search(claim) and not (_TT_PROOF.search(claim) and _TT_EVIDENCE.search(claim)):
                self.stats["skipped_counterfactual"] += 1    # a prediction about an altered timeline, not a fact
                continue
            key = _norm(claim)
            nums = set(re.findall(r"\d+", key))
            # the same claim only if the dates/numbers are IDENTICAL: "...in 1919" must not reuse a verdict
            # about "...in 1915" (that turned the correction of a wrong date into "corrections" of right ones)
            cached = next((v for k, v in self.verdicts.items()
                           if set(re.findall(r"\d+", k)) == nums and fuzz.token_set_ratio(k, key) >= 90), None)
            if cached is not None:
                self.stats["cache_hits"] += 1
                if cached:
                    found.append(dict(cached, claim=quote))
                continue
            self.stats["claims_checked"] += 1
            if _TT_PROOF.search(claim) and _TT_EVIDENCE.search(claim):
                finding = {"claim": quote, "correction": "time travel to the past has never been demonstrated by any "
                           "experiment or study", "kind": "contradicted", "title": ""}
                self.verdicts[key] = finding
                self.stats["contradicted"] += 1
                found.append(finding)
                continue
            entry = await self.knowledge.search(query)
            if entry is None:
                self.verdicts[key] = {}
                continue
            v = await self.llm.complete_json(
                [{"role": "system", "content": P.VERIFY_REF_SYSTEM},
                 {"role": "user", "content": f"Claim: {claim}\n\nReference (Wikipedia: {entry.title}):\n{entry.extract}"}],
                P.VERIFY_REF_SCHEMA, s, name="verify", pin=pin, slot="factcheck", priority=2, valid=valid)
            verdict = str((v or {}).get("verdict", "")).strip().lower()
            corr = str((v or {}).get("correction", "")).strip()
            if verdict != "supported" and await self._nli_entails(entry.extract, claim):
                verdict = "supported"                        # the reference entails it; the small verifier missed it
                self.stats["nli_supported"] += 1
            finding: dict[str, str] = {}
            corr_specs = _specifics(corr)
            relevant = fuzz.token_set_ratio(_norm(entry.title), _norm(claim)) >= 45
            if verdict == "contradicted" and corr and relevant and not _META.search(corr) \
                    and not _BAD_CORR.search(corr) \
                    and corr_specs & _specifics(entry.extract) \
                    and corr_specs - _specifics(claim) \
                    and fuzz.token_set_ratio(_norm(claim), _norm(corr)) < 90 \
                    and await self._nli_contradicts(entry.extract, claim):
                finding = {"claim": quote, "correction": f"{corr} (Wikipedia: {entry.title})",
                           "kind": "contradicted", "title": entry.title}
                self.stats["contradicted"] += 1
            elif verdict == "not_mentioned" and await self._named_but_absent(claim + " " + quote, entry):
                # a specifically NAMED event/organisation that the best-matching article never mentions
                # (e.g. "the 1921 Kalinga Movement"); hypotheticals without such a name are not flagged
                finding = {"claim": quote, "correction": "no record found", "kind": "unverified",
                           "title": entry.title}
                self.stats["unverified"] += 1
            else:
                self.stats["supported"] += verdict == "supported"
            self.verdicts[key] = finding
            if finding:
                found.append(finding)
        return found

    async def _nli_contradicts(self, reference: str, claim: str) -> bool:
        """FEVER-style gate: some reference sentence must CONTRADICT the claim (NLI), not merely fail to match.
        The LLM verifier alone produced e.g. "Ottoman Empire dissolved in 1922, not after 1915" for a hypothetical."""
        if self.nli is None:
            return True
        try:
            con, ent = await asyncio.to_thread(self.nli.verify, reference, claim)
        except Exception:  # noqa: BLE001
            return True
        if con >= 0.5 and con > ent:
            return True
        self.stats["rejected_verification"] += 1
        return False

    async def _nli_entails(self, reference: str, claim: str) -> bool:
        if self.nli is None:
            return False
        try:
            con, ent = await asyncio.to_thread(self.nli.verify, reference, claim)
        except Exception:  # noqa: BLE001
            return False
        return ent >= 0.6 and ent > con

    @staticmethod
    def _names(text: str) -> list[str]:
        names = [m.group(0) for m in _PROPER.finditer(text) if m.group(0).split()[0] not in _NOT_NAMES]
        names += [m.group(1) for m in _CAPWORD.finditer(text) if m.group(1).split()[0] not in _NOT_NAMES]
        out: list[str] = []
        for n in names:
            if n.lower() not in (o.lower() for o in out):
                out.append(n)
        return out

    async def _named_but_absent(self, text: str, entry: Any) -> bool:
        """True only for a NAME that Wikipedia does not know at all. The claim's best-matching article not
        mentioning a name is weak evidence ("1938 Anschluss" was flagged because the query found the referendum
        article), so each missing name is searched on its own; any article about it means the name is real."""
        names = [n for n in self._names(text) if not any(n in d.split() or d in n.split() for d in self.names)]
        if not names:
            return False
        hay = _norm(entry.title + " " + entry.extract)
        missing = [n for n in names if _norm(n) not in hay]
        if len(missing) < len(names):
            return False                      # at least one named thing is in the reference: claim is anchored
        for n in missing[:3]:
            try:
                e = await self.knowledge.search(n)
            except Exception:  # noqa: BLE001
                return False                  # cannot confirm absence -> never accuse
            if e is None:
                continue
            if fuzz.partial_ratio(_norm(n), _norm(e.title)) >= 85 or _norm(n) in _norm(e.extract):
                self.stats["rescued_by_entity_search"] += 1
                return False
        return True

    # ---------------------------------------------------------------- offline fallback (model knowledge only)
    def _plausible(self, claim: str, corr: str) -> bool:
        if not corr or _META.search(corr) or any(n.lower() in corr.lower() for n in self.names):
            return False
        if fuzz.token_set_ratio(_norm(claim), _norm(corr)) >= 85:
            return False
        return bool(_specifics(corr) - _specifics(claim))

    async def _verify(self, statement: str, pin: int, valid) -> str:
        s = self.sampling.copy()
        s.max_tokens = 4
        txt = await self.llm.complete([{"role": "system", "content": P.VERIFY_SYSTEM},
                                       {"role": "user", "content": f"Statement: {statement}"}],
                                      s, pin=pin, slot="factcheck", priority=2, valid=valid)
        m = re.search(r"\b(TRUE|FALSE|UNSURE)\b", txt.upper())
        return m.group(1) if m else "UNSURE"

    async def _check_model_only(self, sents: list[str], speaker: str, pin: int, valid) -> list[dict[str, str]]:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
        out = await self.llm.complete_json(
            [{"role": "system", "content": P.FACT_SYSTEM},
             {"role": "user", "content": f"Sentences spoken by {speaker}:\n{numbered}"}],
            P.FACT_SCHEMA, self.sampling, name="factcheck", pin=pin, slot="factcheck", priority=2, valid=valid)
        found = []
        for v in (out or {}).get("verdicts") or []:
            try:
                idx, conf = int(v.get("id", 0)) - 1, float(v.get("confidence", 0))
            except (TypeError, ValueError):
                continue
            if not (0 <= idx < len(sents)) or v.get("verdict") != "inaccurate" or conf < self.min_confidence:
                continue
            claim, corr = sents[idx], str(v.get("correction", "")).strip()
            if not self._plausible(claim, corr):
                self.stats["rejected_filters"] += 1
                continue
            if (await self._verify(claim, pin, valid) != "FALSE"
                    or await self._verify(corr, pin, valid) != "TRUE"):
                self.stats["rejected_verification"] += 1
                continue
            found.append({"claim": claim[:220], "correction": corr[:200], "kind": "contradicted", "title": ""})
            self.stats["contradicted"] += 1
        return found
