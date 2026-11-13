"""Grounded world knowledge from Wikipedia (retrieval instead of model memory).

Small models confidently misdate well-known events ("the 1938 Reichstag fire": it was 27 February 1933), and
once a wrong date is spoken, BOTH debaters keep repeating it. An LLM fact-checker judging from its own
memory cannot fix this reliably, and under load it never gets GPU time. This module grounds facts in an
external source and needs no GPU at all:

  1. Fact sheet (session start): the model names the real events/people the resolution will invoke; their
     Wikipedia summaries become a REFERENCE FACTS block in the debaters' static system prompt (prefix-cached).
  2. Observation (after every turn, background HTTP): "YEAR + named event" pairs ("1938 Reichstag fire",
     "the Night of Broken Glass in 1938") and unfamiliar organisation names are looked up (search -> page
     summary, cached). An event whose summary has ONE defining year gives a deterministic date check.
     Organisation names with no Wikipedia match are reported as possibly invented.
  3. In-line correction (before TTS, zero latency): once an event is in the cache, any later sentence that
     attaches a different year to it is corrected before it is spoken ("1938 Reichstag fire" -> "1933 ...").
  4. References for the LLM fact-checker (retrieval-augmented verification, as in FActScore / SAFE).

Network failures disable the module silently; everything else keeps working offline.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import httpx
from rapidfuzz import fuzz

log = logging.getLogger("knowledge")

API = "https://{lang}.wikipedia.org/w/api.php"
REST = "https://{lang}.wikipedia.org/api/rest_v1/page/summary/"
UA = "InfiniteDebate/1.0 (educational multi-agent debate demo; contact: local user)"

_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_DASH = re.compile(r"[\u2014\u2013]")
EVENT_NOUNS = {"fire", "laws", "law", "treaty", "revolution", "massacre", "uprising", "putsch", "assassination",
               "crisis", "pogrom", "war", "trials", "trial", "conference", "agreement", "pact", "act", "genocide",
               "famine", "purge", "purges", "crash", "invasion", "bombing", "riots", "coup", "election",
               "rebellion", "siege", "battle", "attack", "decree", "accords", "accord", "armistice", "blockade",
               "occupation", "annexation", "partition", "deportation", "deportations", "olympics", "night"}
CONNECT = {"of", "the", "de", "von", "der", "du", "la", "on"}
ORG_NOUNS = {"Group", "Party", "Movement", "Society", "Army", "Brigade", "Front", "Union", "Committee",
             "Institute", "League", "Council", "Organisation", "Organization", "Faction", "Cell", "Network"}
_STOPCAPS = {"I", "The", "A", "An", "If", "But", "Yet", "And", "So", "This", "That", "My", "Your", "Ada", "Basil"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'"))).strip()


def _clean_tok(t: str) -> str:
    t = t.strip(".,;:!?\u201c\u201d\"()[]\u2014\u2013-")
    return re.sub(r"[\u2019']s$", "", t)          # "fire's" -> "fire"


@dataclass
class Entry:
    title: str
    extract: str
    years: list[int] = field(default_factory=list)
    defining_year: int | None = None

    def line(self, n: int = 240) -> str:
        ex = re.sub(r"\s*\([^()]*\)", "", self.extract or "")      # drop pronunciations / glosses
        ex = re.sub(r"\s+", " ", ex).strip()
        first = re.split(r"(?<=[a-z0-9\])][.!?])\s+(?=[A-Z])", ex)[0] if ex else ""
        return f"{self.title}: {first[:n]}"


def _phrase_after(tokens: list[str]) -> str | None:
    out: list[str] = []
    for raw in tokens[:7]:
        t = _clean_tok(raw)
        if not t:
            break
        ok = t[0].isupper() or t.lower() in EVENT_NOUNS or (t.lower() in CONNECT and out)
        if not ok:
            break
        out.append(t)
        if raw != t and raw[-1] in ".,;:!?—":
            break
    while out and out[-1].lower() in CONNECT:
        out.pop()
    if out and not any(w[0].isupper() and w not in _STOPCAPS for w in out):
        # bare event noun ("the 1938 fire"): resolved later against events named in the same text
        return "@" + out[-1].lower() if out[-1].lower() in EVENT_NOUNS else None
    return " ".join(out) if out else None


def _phrase_before(tokens: list[str]) -> str | None:
    out: list[str] = []
    for raw in reversed(tokens[-7:]):
        t = _clean_tok(raw)
        if not t:
            break
        ok = t[0].isupper() or t.lower() in EVENT_NOUNS or t.lower() in CONNECT
        if not ok:
            break
        out.insert(0, t)
        if raw != t and raw[0] in "“\"(":
            break
    while out and out[0].lower() in CONNECT:
        out.pop(0)
    if not any(w[0].isupper() and w not in _STOPCAPS for w in out):
        return None
    return " ".join(out) if out else None


def year_mentions(text: str) -> list[tuple[str, int, int, int]]:
    """(event phrase, year, year_start, year_end) for "1938 Reichstag fire" / "Night of Broken Glass in 1938"."""
    out = []
    for m in _YEAR.finditer(text):
        if text[m.end():m.end() + 1] == "s":          # "1920s": a decade, not a date claim
            continue
        after = _DASH.sub(" \u2014 ", text[m.end():]).split()
        p = _phrase_after(after)
        if not p:
            before = _DASH.sub(" \u2014 ", text[:m.start()]).split()
            if before and before[-1].lower() in ("in", "of", "on"):
                p = _phrase_before(before[:-1])
        if p and (p.startswith("@") or len(p) >= 4):
            out.append((p, int(m.group(1)), m.start(), m.end()))
    return out


def org_mentions(text: str) -> list[str]:
    out = []
    for m in re.finditer(r"\b(?:[A-Z][\w’'-]+\s+){1,4}(" + "|".join(ORG_NOUNS) + r")\b", text):
        words = m.group(0).split()
        if words[0] not in _STOPCAPS and len(words) >= 3:
            out.append(m.group(0))
    return out


class WikiKnowledge:
    def __init__(self, enabled: bool = True, lang: str = "en", timeout: float = 12.0) -> None:
        self.enabled = enabled
        self.lang = lang
        self.client = httpx.AsyncClient(headers={"User-Agent": UA}, timeout=timeout, follow_redirects=True)
        self.cache: dict[str, Entry | None] = {}
        self._fails = 0
        self._sem = asyncio.Semaphore(4)
        self._inflight: dict[str, asyncio.Future] = {}
        self.disabled_reason = ""
        self._open_until = 0.0     # circuit breaker: skip network calls until this monotonic time
        self.trips = 0
        self.stats = {"lookups": 0, "hits": 0, "misses": 0, "date_corrections": 0, "errors": 0}

    async def close(self) -> None:
        await self.client.aclose()

    def available(self) -> bool:
        """Enabled AND the circuit breaker is closed. Transient network errors pause lookups for two minutes
        instead of disabling grounding for the whole run (which is what happened with 3 timeouts)."""
        return self.enabled and time.monotonic() >= self._open_until

    # ---------------------------------------------------------------- retrieval
    async def lookup(self, phrase: str) -> Entry | None:
        """Named-thing lookup: the result must plausibly BE the thing named (title/extract match)."""
        return await self._fetch(phrase, _norm(phrase), relevance=True)

    async def search(self, query: str) -> Entry | None:
        """Free-text search for claim verification (SAFE-style): best page for a query, no name match needed."""
        return await self._fetch(query, "q:" + _norm(query), relevance=False)

    async def _fetch(self, phrase: str, key: str, relevance: bool) -> Entry | None:
        if not key.strip(": ") or not self.available():
            return self.cache.get(key)
        if key in self.cache:
            return self.cache[key]
        task = self._inflight.get(key)
        if task is None:     # identical concurrent lookups share one request
            task = asyncio.ensure_future(self._fetch_uncached(phrase, key, relevance))
            self._inflight[key] = task
            task.add_done_callback(lambda _t, k=key: self._inflight.pop(k, None))
        return await asyncio.shield(task)

    async def _fetch_uncached(self, phrase: str, key: str, relevance: bool) -> Entry | None:
        async with self._sem:    # polite: at most 4 concurrent requests, results cached forever
            if key in self.cache:
                return self.cache[key]
            self.stats["lookups"] += 1
            try:
                for attempt in range(2):          # one retry with backoff on timeouts / 429 / 5xx
                    try:
                        r = await self.client.get(API.format(lang=self.lang), params={
                            "action": "query", "list": "search", "srsearch": phrase, "srlimit": 1,
                            "format": "json"})
                        if r.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                            await asyncio.sleep(float(r.headers.get("retry-after", 2)))
                            continue
                        r.raise_for_status()
                        break
                    except (httpx.TimeoutException, httpx.TransportError):
                        if attempt == 1:
                            raise
                        await asyncio.sleep(2)
                hits = r.json().get("query", {}).get("search", [])
                entry = None
                if hits:
                    title = hits[0]["title"]
                    s = await self.client.get(REST.format(lang=self.lang) + quote(title.replace(" ", "_"), safe=""))
                    if s.status_code == 200:
                        js = s.json()
                        extract = str(js.get("extract", ""))
                        if js.get("type") != "disambiguation" and extract and (
                                not relevance or self._relevant(phrase, title, extract)):
                            first2 = " ".join(re.split(r"(?<=[.!?])\s+", extract)[:2])
                            years = [int(y) for y in _YEAR.findall(first2)]
                            entry = Entry(title=title, extract=extract[:900], years=years,
                                          defining_year=years[0] if years and len(set(years)) == 1 else None)
                self._fails = 0
            except Exception as e:  # noqa: BLE001
                self.stats["errors"] += 1
                self._fails += 1
                if self._fails >= 3:
                    self._fails = 0
                    self.trips += 1
                    self._open_until = time.monotonic() + 120
                    self.disabled_reason = f"{type(e).__name__}: {e}"
                    log.warning("Wikipedia unreachable (%s); pausing lookups for 2 minutes", e)
                return None
            self.cache[key] = entry
            self.stats["hits" if entry else "misses"] += 1
            return entry

    @staticmethod
    def _relevant(phrase: str, title: str, extract: str) -> bool:
        p = phrase.lower()
        return (fuzz.token_set_ratio(p, title.lower()) >= 70 or fuzz.partial_ratio(p, extract.lower()) >= 85)

    def cached(self, phrase: str) -> Entry | None:
        return self.cache.get(_norm(phrase))

    def entry_for(self, phrase: str, text: str) -> Entry | None:
        """Cache-only resolution. Handles "Reichstag" -> the "Reichstag fire" entry when the text says
        "Reichstag fire", and a bare "@fire" -> the cached event named in the same text whose title ends in it."""
        low = text.lower()
        if phrase.startswith("@"):
            noun = phrase[1:]
            for e in self.cache.values():
                if e and e.title.lower().split()[-1] == noun and e.title.lower() in low:
                    return e
            return None
        for cand in self.cache.values():   # prefer a longer known title that the text actually uses
            if cand and cand.title.lower().startswith(phrase.lower() + " ") and cand.title.lower() in low:
                return cand
        return self.cached(phrase)

    # ---------------------------------------------------------------- fact sheet
    async def build_sheet(self, entities: list[str], limit: int = 8, timeout: float = 45.0) -> str:
        """Concurrent lookups; returns whatever finished within `timeout` (the rest keeps running in the
        background and fills the cache, so `sheet_from_cache` can complete the sheet later)."""
        if not self.available() or not entities:
            return ""
        tasks = [asyncio.ensure_future(self.lookup(e)) for e in entities[:limit]]
        await asyncio.wait(tasks, timeout=timeout)
        return self.sheet_from_cache(entities[:limit])

    def sheet_from_cache(self, entities: list[str]) -> str:
        seen, lines = set(), []
        for name in entities:
            e = self.cached(name)
            if e and e.title not in seen:
                seen.add(e.title)
                lines.append("- " + e.line())
        return "\n".join(lines)

    def references_for(self, text: str, limit: int = 4) -> list[Entry]:
        out, seen = [], set()
        for p, *_ in year_mentions(text):
            e = self.entry_for(p, text)
            if e and e.title not in seen:
                seen.add(e.title)
                out.append(e)
        return out[:limit]

    # ---------------------------------------------------------------- deterministic date checks
    def correct_dates(self, text: str) -> tuple[str, list[str]]:
        """In-line, cache-only (no I/O): fix a wrong year attached to a known single-date event."""
        fixes, out, shift = [], text, 0
        for phrase, year, a, b in year_mentions(text):
            e = self.entry_for(phrase, text)
            if not e or e.defining_year is None or e.defining_year == year or abs(e.defining_year - year) > 40:
                continue
            out = out[:a + shift] + str(e.defining_year) + out[b + shift:]
            shift += len(str(e.defining_year)) - (b - a)
            fixes.append(f"{e.title} {year}\u2192{e.defining_year}")
            self.stats["date_corrections"] += 1
        return out, fixes

    async def observe(self, text: str, max_new: int = 5) -> tuple[list[tuple[str, int, int, str]], list[str]]:
        """Background, after a turn: look up new event/organisation names; return
        (date mismatches [(phrase, said, actual, title)], organisation names with no Wikipedia match)."""
        if not self.available():
            return [], []
        pairs = year_mentions(text)
        orgs = org_mentions(text)
        todo = [p for p, *_ in pairs if not p.startswith("@") and _norm(p) not in self.cache
                and self.entry_for(p, text) is None] + [o for o in orgs if _norm(o) not in self.cache]
        for p in list(dict.fromkeys(todo))[:max_new]:
            await self.lookup(p)
        mism = []
        for phrase, year, _, _ in pairs:
            e = self.entry_for(phrase, text)
            if e and e.defining_year and e.defining_year != year and abs(e.defining_year - year) <= 40:
                mism.append((e.title, year, e.defining_year, e.title))
        unknown = [o for o in orgs if _norm(o) in self.cache and self.cache[_norm(o)] is None]
        return mism, unknown
