"""MemorySystem: the cognitive-inspired tiered memory facade.

  L0  working memory    hot, verbatim, bounded window (in RAM)               -> recency / exact wording
  L1  episodic memory   rolling, citation-verified recursive summaries     -> the debate's arc
  L2  semantic memory   atomic argument graph (claims, rebuttals, questions,  -> what was argued, by whom,
                        concessions) with status + provenance + verbatim span    and what is still open
  L2p private memory    per-agent strategy notes (reflection), owner-scoped  -> information asymmetry
  L3  persistent store  SQLite WAL + FTS5 + embeddings                       -> survives restarts / resume

Retrieval = hybrid BM25 + dense with Reciprocal Rank Fusion, re-scored by relevance x recency x
importance (Generative Agents, arXiv:2304.03442) with Ebbinghaus retention R = exp(-dt/(tau*S)),
where strength S grows each time a memory is recalled (MemoryBank, arXiv:2305.10250); diversified
with MMR; abstains below a similarity floor instead of returning near-misses (no-hallucination)."""
from __future__ import annotations

import math

import numpy as np

from ..config import AppConfig
from .embed import Embedder, VectorIndex
from .store import MemoryRow, Store, Turn
from .working import WorkingMemory

STATUS_BONUS = {"open": 1.0, "contested": 0.8, "answered": 0.3, "conceded": 0.6, "note": 0.5, "lapsed": 0.3,
                "disputed": 0.9}
CHALLENGE_MAX_SHOWN = 2      # a challenge shown twice without being linked as answered lapses
CHALLENGE_MAX_AGE = 12       # turns


class MemorySystem:
    def __init__(self, cfg: AppConfig, store: Store, sid: str, embedder: Embedder,
                 names: dict[str, str]) -> None:
        self.cfg, self.store, self.sid, self.embedder = cfg, store, sid, embedder
        self.names = names  # speaker key -> display name (mutable, shared with orchestrator)
        self.index = VectorIndex(embedder.dim)
        self.cache: dict[int, MemoryRow] = {}
        rows = store.load_memories(sid, embedder.dim)
        missing = [m for m in rows if m.emb is None]
        if missing:
            for m, v in zip(missing, embedder.encode([m.text for m in missing])):
                m.emb = v
        for m in rows:
            self.cache[m.id] = m
            self.index.add(m.id, m.emb)
        self.working = WorkingMemory(cfg.working_turns, cfg.working_token_budget)
        self.challenge_shown: dict[int, int] = {}
        self.disputes: dict[int, str] = {}                         # memory id -> correction
        self.turn_disputes: dict[int, list[tuple[str, str]]] = {}  # turn -> [(claim, correction)]
        # argument families: the same argument re-stated in new words collapses into one family
        self.family_sim = getattr(cfg, "family_sim", 0.84)
        self.family_of: dict[int, int] = {}                      # memory id -> family head id
        self.family_turns: dict[int, set[int]] = {}              # head id -> turns where it was argued
        self.family_heads: dict[str, list[int]] = {"A": [], "B": []}
        self.turn_args: dict[int, list[tuple[int, bool]]] = {}   # turn -> [(head id, was a restatement)]
        for m in rows:
            self._note_family(m, m.id)
        self.pending_evicted: list[Turn] = []
        self.now_turn = store.max_turn(sid)
        self._bootstrap()

    def _bootstrap(self) -> None:
        """Resume: refill the hot window and queue any evicted-but-unsummarized turns."""
        if self.now_turn == 0:
            return
        recent = self.store.recent_turns(self.sid, self.cfg.working_turns)
        for t in recent:
            self.working.add(t)
        lo = self.store.last_summarized_turn(self.sid) + 1
        hi = min(t.turn_no for t in self.working.window()) - 1 if self.working.turns else self.now_turn
        if hi >= lo:
            self.pending_evicted = self.store.turns_range(self.sid, lo, hi)

    # ---------------------------------------------------------------- turns
    def record_turn(self, t: Turn) -> None:
        self.store.add_turn(self.sid, t)
        self.now_turn = max(self.now_turn, t.turn_no)
        self.pending_evicted.extend(self.working.add(t))

    def get_turn(self, n: int) -> Turn | None:
        for t in self.working.turns:
            if t.turn_no == n:
                return t
        return self.store.get_turn(self.sid, n)

    def label(self, speaker: str, fallback: str = "") -> str:
        if speaker == "MOD":
            return "Moderator"
        if speaker == "USER":
            return "Audience member"
        return self.names.get(speaker, fallback or speaker)

    # ---------------------------------------------------------------- argument families
    def _note_family(self, m: MemoryRow, mid: int) -> None:
        if m.mtype not in ("claim", "evidence", "rebuttal") or m.speaker not in self.family_heads or m.emb is None:
            return
        head, best = None, self.family_sim
        for hid in self.family_heads[m.speaker]:
            if hid == mid:
                continue
            sim = float(m.emb @ self.cache[hid].emb) if hid in self.cache else 0.0
            if sim >= best:
                head, best = hid, sim
        if head is None:
            head = mid
            self.family_heads[m.speaker].append(mid)
            self.family_turns[head] = set()
        restated = bool(self.family_turns[head] - {m.source_turn})
        self.family_of[mid] = head
        self.family_turns[head].add(m.source_turn)
        self.turn_args.setdefault(m.source_turn, []).append((head, restated))

    # ---------------------------------------------------------------- disputed world-facts
    @staticmethod
    def _claim_match(m: MemoryRow, claim: str) -> bool:
        from rapidfuzz import fuzz
        a, b = claim.lower(), (m.quote or m.text).lower()
        return fuzz.partial_ratio(a, b) >= 70 or fuzz.token_set_ratio(a, m.text.lower()) >= 70

    def mark_disputed(self, turn_no: int, claim: str, correction: str) -> None:
        """Called by the fact checker; also applies to memories of that turn extracted later."""
        self.turn_disputes.setdefault(turn_no, []).append((claim, correction))
        for m in self.cache.values():
            if m.source_turn == turn_no and m.owner == "shared" and self._claim_match(m, claim):
                self.disputes[m.id] = correction
                self.set_status(m.id, "disputed")

    def _apply_disputes(self, m: MemoryRow) -> None:
        for claim, corr in self.turn_disputes.get(m.source_turn, []):
            if self._claim_match(m, claim):
                self.disputes[m.id] = corr
                self.set_status(m.id, "disputed")
                return

    def spent_arguments(self, speaker: str, min_turns: int = 2, limit: int = 6) -> list[tuple[str, int]]:
        """Arguments this speaker has already made in >= min_turns different turns: (gist, times)."""
        fams = [(self.cache[h].text, len(self.family_turns[h])) for h in self.family_heads.get(speaker, [])
                if h in self.cache and len(self.family_turns[h]) >= min_turns]
        fams.sort(key=lambda x: -x[1])
        return fams[:limit]

    def turn_restatement(self, turn_no: int) -> tuple[int, int, str]:
        """(#argument items in the turn, #that re-state an earlier argument, example gist)."""
        items = self.turn_args.get(turn_no, [])
        rest = [h for h, r in items if r]
        ex = self.cache[rest[0]].text if rest and rest[0] in self.cache else ""
        return len(items), len(rest), ex

    def turn_points(self, turn_no: int, speaker: str, limit: int = 3) -> list[str]:
        rows = [m for m in self.cache.values() if m.source_turn == turn_no and m.speaker == speaker
                and m.owner == "shared" and m.mtype != "strategy"]
        rows.sort(key=lambda m: -m.importance)
        return [m.text for m in rows[:limit]]

    # ---------------------------------------------------------------- semantic memory
    def add_memory(self, m: MemoryRow, dedupe_sim: float = 0.93) -> tuple[int, bool]:
        """ADD-only with near-duplicate reinforcement (returns (id, is_new))."""
        if m.emb is None:
            m.emb = self.embedder.encode([m.text])[0]
        if len(self.index):
            sims = self.index.sims(m.emb)
            for i in np.argsort(-sims)[:5]:
                if sims[i] < dedupe_sim:
                    break
                old = self.cache[self.index.ids[i]]
                if old.owner == m.owner and old.speaker == m.speaker and old.mtype == m.mtype:
                    old.strength += 1.0
                    old.importance = max(old.importance, m.importance)
                    old.last_access = self.now_turn
                    self.store.reinforce(old)
                    head = self.family_of.get(old.id)
                    if head is not None:   # near-verbatim re-statement: count the use against the family
                        restated = bool(self.family_turns[head] - {m.source_turn})
                        self.family_turns[head].add(m.source_turn)
                        self.turn_args.setdefault(m.source_turn, []).append((head, restated))
                    return old.id, False
        mid = self.store.add_memory(self.sid, m)
        m.id = mid
        self.cache[mid] = m
        self.index.add(mid, m.emb)
        if m.owner == "shared":
            self._note_family(m, mid)
            self._apply_disputes(m)
        return mid, True

    def set_status(self, mid: int, status: str) -> None:
        m = self.cache.get(mid)
        if m is not None and m.status != status:
            m.status = status
            self.store.set_memory_status(mid, status)

    def _visible(self, m: MemoryRow, viewer: str) -> bool:
        return m.owner == "shared" or m.owner == viewer

    def retrieve(self, query: str, viewer: str, k: int | None = None) -> list[MemoryRow]:
        k = k or self.cfg.retrieve_k
        if not query.strip() or not self.cache:
            return []
        hot = self.working.turn_numbers()   # already verbatim in context -> don't spend tokens twice
        q = self.embedder.encode([query], query=True)[0]
        sims = self.index.sims(q)
        dense_rank: dict[int, int] = {}
        for i in np.argsort(-sims)[:80]:
            m = self.cache[self.index.ids[i]]
            if m.mtype != "strategy" and self._visible(m, viewer) and m.source_turn not in hot:
                dense_rank[m.id] = len(dense_rank)
        sparse_rank: dict[int, int] = {}
        for mid in self.store.fts_memories(self.sid, query, 80):
            m = self.cache.get(mid)
            if m and m.mtype != "strategy" and self._visible(m, viewer) and m.source_turn not in hot:
                sparse_rank[mid] = len(sparse_rank)
        rrf_max = 2.0 / 61.0
        scored: list[tuple[float, MemoryRow]] = []
        for mid in set(dense_rank) | set(sparse_rank):
            m = self.cache[mid]
            sim = float(m.emb @ q)
            if sim < self.cfg.retrieval_min_sim and mid not in sparse_rank:
                continue  # abstain: weak dense-only matches are where retrieval hallucination starts
            rrf = (1.0 / (61 + dense_rank.get(mid, 10_000)) + 1.0 / (61 + sparse_rank.get(mid, 10_000))) / rrf_max
            age = max(0, self.now_turn - m.last_access)
            retention = math.exp(-age / (self.cfg.retention_tau * max(1.0, m.strength)))
            score = (0.55 * rrf + 0.15 * retention + 0.18 * (m.importance / 10.0)
                     + 0.12 * STATUS_BONUS.get(m.status, 0.5))
            scored.append((score, m))
        scored.sort(key=lambda x: -x[0])
        pool = scored[: 4 * k]
        chosen: list[MemoryRow] = []
        while pool and len(chosen) < k:   # Maximal Marginal Relevance, lambda = 0.75
            def mmr(sm: tuple[float, MemoryRow]) -> float:
                red = max((float(sm[1].emb @ c.emb) for c in chosen), default=0.0)
                return 0.75 * sm[0] - 0.25 * red
            best = max(pool, key=mmr)
            pool.remove(best)
            chosen.append(best[1])
        for m in chosen:  # spaced-repetition reinforcement on recall
            m.strength += 0.5
            m.access_count += 1
            m.last_access = self.now_turn
        self.store.touch_memories(chosen)
        return chosen

    def open_challenges(self, viewer: str, limit: int = 3) -> list[MemoryRow]:
        rows = [m for m in self.cache.values()
                if m.owner == "shared" and m.speaker != viewer and m.status == "open"
                and m.mtype in ("question", "rebuttal") and self.now_turn - m.source_turn <= CHALLENGE_MAX_AGE]
        rows.sort(key=lambda m: (m.source_turn, m.importance), reverse=True)
        return rows[:limit]

    def mark_challenges_shown(self, ids: list[int]) -> None:
        """Small curators often fail to link an answer to the challenge it answers; without this, the same
        challenge is re-served every turn and the debater keeps re-answering it (a repetition source)."""
        for mid in ids:
            self.challenge_shown[mid] = self.challenge_shown.get(mid, 0) + 1
            if self.challenge_shown[mid] >= CHALLENGE_MAX_SHOWN:
                self.set_status(mid, "lapsed")

    def strategy_notes(self, viewer: str, limit: int = 3) -> list[MemoryRow]:
        rows = [m for m in self.cache.values() if m.owner == viewer and m.mtype == "strategy"]
        rows.sort(key=lambda m: m.id, reverse=True)
        return rows[:limit]

    def recent_claims(self, limit: int = 14) -> list[MemoryRow]:
        rows = [m for m in self.cache.values() if m.owner == "shared" and m.mtype != "strategy"]
        rows.sort(key=lambda m: m.id, reverse=True)
        return rows[:limit]

    def render(self, m: MemoryRow, viewer: str | None = None) -> str:
        """Paraphrase + the verified verbatim span. Debaters were quoting paraphrases as if they were
        exact words; giving them the real words (clearly marked) makes correct quoting the easy path."""
        mine = viewer is not None and m.speaker == viewer
        who = "YOU" if mine else self.label(m.speaker)
        flag = " (unverified real-world claim)" if m.empirical else ""
        if m.id in self.disputes:
            flag = f" [DISPUTED by fact-check — actually: {self.disputes[m.id]}]"
        exact = f" | exact words [T{m.source_turn}]: \u201c{m.quote}\u201d" if m.quote else ""
        own = " (already argued by you: extend it with something new, never restate it)" \
            if mine and m.mtype in ("claim", "evidence") else ""
        return f"[M{m.id}] {who}, {m.mtype}, {m.status} (paraphrase): {m.text}{flag}{exact}{own}"

    # ---------------------------------------------------------------- episodic memory
    def summary_block(self) -> str:
        parts = [s[3] for s in self.store.summaries(self.sid, 1, unconsumed_only=True)[-1:]]
        parts += [s[3] for s in self.store.summaries(self.sid, 0, unconsumed_only=True)]
        return "\n".join(parts)

    def scoreboard(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for m in self.cache.values():
            if m.owner != "shared":
                continue
            d = out.setdefault(self.label(m.speaker), {})
            d[f"{m.mtype}:{m.status}"] = d.get(f"{m.mtype}:{m.status}", 0) + 1
        return out
