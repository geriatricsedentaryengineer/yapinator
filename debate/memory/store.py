"""L3 persistent store: SQLite (WAL) + FTS5/BM25 for turns and memories.

Everything carries provenance (session, turn number, speaker); nothing is ever deleted —
memories are only re-statused (open/contested/conceded/answered) so the record is auditable."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, topic TEXT, resolution TEXT, created REAL, meta TEXT);
CREATE TABLE IF NOT EXISTS turns(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, turn_no INTEGER, speaker TEXT, name TEXT,
  kind TEXT, text TEXT, phase TEXT, ts REAL, flags TEXT, UNIQUE(session_id, turn_no));
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(text, content='turns', content_rowid='id',
  tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
  INSERT INTO turns_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, owner TEXT, mtype TEXT, speaker TEXT,
  text TEXT, quote TEXT, source_turn INTEGER, importance REAL, strength REAL, last_access INTEGER,
  access_count INTEGER DEFAULT 0, status TEXT, targets TEXT, verified INTEGER, empirical INTEGER,
  emb BLOB, created REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, content='memories', content_rowid='id',
  tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE IF NOT EXISTS summaries(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, level INTEGER, from_turn INTEGER,
  to_turn INTEGER, text TEXT, consumed INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS agenda(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, question TEXT, status TEXT,
  created_turn INTEGER, emb BLOB);
CREATE INDEX IF NOT EXISTS ix_turns ON turns(session_id, turn_no);
CREATE INDEX IF NOT EXISTS ix_mem ON memories(session_id, owner);
CREATE INDEX IF NOT EXISTS ix_sum ON summaries(session_id, level, consumed);
"""

_STOP = set("""a an the and or but if then than that this those these there their they them it its is are was were be
been being have has had do does did of to in on for with as at by from into about over under not no so such
what which who whom whose why how when where can could would should will shall may might must you your yours
i me my we our ours he him his she her hers just also very more most much many any some all each other""".split())


def fts_query(text: str, max_terms: int = 24) -> str:
    toks = [t for t in re.findall(r"[A-Za-z0-9]{3,}", text.lower()) if t not in _STOP]
    toks = list(dict.fromkeys(toks))[:max_terms]
    return " OR ".join(f'"{t}"' for t in toks)


@dataclass
class Turn:
    turn_no: int
    speaker: str          # "A" | "B" | "MOD" | "USER"
    kind: str             # "agent" | "moderator" | "audience" | "moderator_user"
    text: str
    name: str = ""
    phase: str = ""
    flags: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)


@dataclass
class MemoryRow:
    id: int
    owner: str            # "shared" | "A" | "B"  (private notes are owner-scoped)
    mtype: str            # claim|evidence|rebuttal|concession|question|strategy
    speaker: str
    text: str
    quote: str
    source_turn: int
    importance: float
    strength: float
    last_access: int
    access_count: int
    status: str           # open|contested|conceded|answered|note
    targets: list[int]
    verified: bool
    empirical: bool
    emb: np.ndarray | None = None


class Store:
    def __init__(self, path: str) -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.lock = threading.RLock()

    def _q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def _x(self, sql: str, args: tuple = ()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, args)
            return cur.lastrowid or 0

    # ---------------------------------------------------------------- sessions
    def create_session(self, topic: str) -> str:
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._x("INSERT INTO sessions(id, topic, resolution, created, meta) VALUES(?,?,?,?,?)",
                (sid, topic, topic, time.time(), "{}"))
        return sid

    def get_session(self, sid: str) -> dict[str, Any] | None:
        rows = self._q("SELECT id, topic, resolution, created, meta FROM sessions WHERE id=?", (sid,))
        if not rows:
            return None
        r = rows[0]
        return {"id": r[0], "topic": r[1], "resolution": r[2], "created": r[3], "meta": json.loads(r[4] or "{}")}

    def list_sessions(self, limit: int = 20) -> list[tuple]:
        return self._q("SELECT s.id, s.topic, (SELECT COUNT(*) FROM turns t WHERE t.session_id=s.id) "
                       "FROM sessions s ORDER BY created DESC LIMIT ?", (limit,))

    def update_session(self, sid: str, resolution: str | None = None, meta: dict | None = None) -> None:
        if resolution is not None:
            self._x("UPDATE sessions SET resolution=? WHERE id=?", (resolution, sid))
        if meta is not None:
            self._x("UPDATE sessions SET meta=? WHERE id=?", (json.dumps(meta), sid))

    # ---------------------------------------------------------------- turns
    def add_turn(self, sid: str, t: Turn) -> None:
        self._x("INSERT INTO turns(session_id, turn_no, speaker, name, kind, text, phase, ts, flags) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (sid, t.turn_no, t.speaker, t.name, t.kind, t.text, t.phase, t.ts, json.dumps(t.flags)))

    @staticmethod
    def _turn(r: tuple) -> Turn:
        return Turn(turn_no=r[0], speaker=r[1], name=r[2], kind=r[3], text=r[4], phase=r[5], ts=r[6],
                    flags=json.loads(r[7] or "[]"))

    _TCOLS = "turn_no, speaker, name, kind, text, phase, ts, flags"

    def get_turn(self, sid: str, turn_no: int) -> Turn | None:
        rows = self._q(f"SELECT {self._TCOLS} FROM turns WHERE session_id=? AND turn_no=?", (sid, turn_no))
        return self._turn(rows[0]) if rows else None

    def recent_turns(self, sid: str, n: int) -> list[Turn]:
        rows = self._q(f"SELECT {self._TCOLS} FROM turns WHERE session_id=? ORDER BY turn_no DESC LIMIT ?", (sid, n))
        return [self._turn(r) for r in reversed(rows)]

    def turns_range(self, sid: str, lo: int, hi: int) -> list[Turn]:
        rows = self._q(f"SELECT {self._TCOLS} FROM turns WHERE session_id=? AND turn_no BETWEEN ? AND ? "
                       "ORDER BY turn_no", (sid, lo, hi))
        return [self._turn(r) for r in rows]

    def max_turn(self, sid: str) -> int:
        r = self._q("SELECT COALESCE(MAX(turn_no), 0) FROM turns WHERE session_id=?", (sid,))
        return int(r[0][0])

    def search_turns(self, sid: str, text: str, limit: int = 8, before: int | None = None) -> list[Turn]:
        q = fts_query(text)
        if not q:
            return []
        sql = (f"SELECT t.turn_no, t.speaker, t.name, t.kind, t.text, t.phase, t.ts, t.flags FROM turns_fts "
               f"JOIN turns t ON t.id = turns_fts.rowid WHERE turns_fts MATCH ? AND t.session_id=?")
        args: tuple = (q, sid)
        if before is not None:
            sql += " AND t.turn_no < ?"
            args += (before,)
        sql += " ORDER BY bm25(turns_fts) LIMIT ?"
        try:
            return [self._turn(r) for r in self._q(sql, args + (limit,))]
        except sqlite3.OperationalError:
            return []

    # ---------------------------------------------------------------- memories
    def add_memory(self, sid: str, m: MemoryRow) -> int:
        emb = m.emb.astype(np.float32).tobytes() if m.emb is not None else None
        return self._x(
            "INSERT INTO memories(session_id, owner, mtype, speaker, text, quote, source_turn, importance, strength, "
            "last_access, access_count, status, targets, verified, empirical, emb, created) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, m.owner, m.mtype, m.speaker, m.text, m.quote, m.source_turn, m.importance, m.strength,
             m.last_access, m.access_count, m.status, json.dumps(m.targets), int(m.verified), int(m.empirical),
             emb, time.time()))

    def load_memories(self, sid: str, dim: int) -> list[MemoryRow]:
        rows = self._q("SELECT id, owner, mtype, speaker, text, quote, source_turn, importance, strength, last_access, "
                       "access_count, status, targets, verified, empirical, emb FROM memories WHERE session_id=? "
                       "ORDER BY id", (sid,))
        out = []
        for r in rows:
            emb = np.frombuffer(r[15], dtype=np.float32).copy() if r[15] else None
            if emb is not None and emb.shape[0] != dim:
                emb = None
            out.append(MemoryRow(id=r[0], owner=r[1], mtype=r[2], speaker=r[3], text=r[4], quote=r[5],
                                 source_turn=r[6], importance=r[7], strength=r[8], last_access=r[9],
                                 access_count=r[10], status=r[11], targets=json.loads(r[12] or "[]"),
                                 verified=bool(r[13]), empirical=bool(r[14]), emb=emb))
        return out

    def set_memory_status(self, mid: int, status: str) -> None:
        self._x("UPDATE memories SET status=? WHERE id=?", (status, mid))

    def touch_memories(self, rows: list[MemoryRow]) -> None:
        with self.lock:
            self.conn.executemany(
                "UPDATE memories SET strength=?, last_access=?, access_count=? WHERE id=?",
                [(m.strength, m.last_access, m.access_count, m.id) for m in rows])

    def reinforce(self, m: MemoryRow) -> None:
        self._x("UPDATE memories SET strength=?, importance=?, last_access=? WHERE id=?",
                (m.strength, m.importance, m.last_access, m.id))

    def fts_memories(self, sid: str, text: str, limit: int = 60) -> list[int]:
        q = fts_query(text)
        if not q:
            return []
        try:
            rows = self._q("SELECT m.id FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid "
                           "WHERE memories_fts MATCH ? AND m.session_id=? ORDER BY bm25(memories_fts) LIMIT ?",
                           (q, sid, limit))
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    # ---------------------------------------------------------------- summaries
    def add_summary(self, sid: str, level: int, lo: int, hi: int, text: str) -> int:
        return self._x("INSERT INTO summaries(session_id, level, from_turn, to_turn, text, created) "
                       "VALUES(?,?,?,?,?,?)", (sid, level, lo, hi, text, time.time()))

    def summaries(self, sid: str, level: int, unconsumed_only: bool = False) -> list[tuple[int, int, int, str]]:
        sql = "SELECT id, from_turn, to_turn, text FROM summaries WHERE session_id=? AND level=?"
        if unconsumed_only:
            sql += " AND consumed=0"
        return self._q(sql + " ORDER BY from_turn", (sid, level))

    def consume_summaries(self, ids: list[int]) -> None:
        with self.lock:
            self.conn.executemany("UPDATE summaries SET consumed=1 WHERE id=?", [(i,) for i in ids])

    def last_summarized_turn(self, sid: str) -> int:
        r = self._q("SELECT COALESCE(MAX(to_turn), 0) FROM summaries WHERE session_id=? AND level=0", (sid,))
        return int(r[0][0])

    # ---------------------------------------------------------------- agenda
    def add_agenda(self, sid: str, question: str, turn: int, emb: np.ndarray | None) -> int:
        return self._x("INSERT INTO agenda(session_id, question, status, created_turn, emb) VALUES(?,?,?,?,?)",
                       (sid, question, "pending", turn, emb.astype(np.float32).tobytes() if emb is not None else None))

    def agenda(self, sid: str) -> list[tuple[int, str, str, np.ndarray | None]]:
        rows = self._q("SELECT id, question, status, emb FROM agenda WHERE session_id=? ORDER BY id", (sid,))
        return [(r[0], r[1], r[2], np.frombuffer(r[3], dtype=np.float32).copy() if r[3] else None) for r in rows]

    def set_agenda_status(self, aid: int, status: str) -> None:
        self._x("UPDATE agenda SET status=? WHERE id=?", (status, aid))

    # ---------------------------------------------------------------- export
    def export_markdown(self, sid: str) -> str:
        s = self.get_session(sid) or {}
        lines = [f"# Debate {sid}", "", f"**Topic:** {s.get('topic', '')}", "",
                 f"**Resolution:** {s.get('resolution', '')}", ""]
        for r in self._q(f"SELECT {self._TCOLS} FROM turns WHERE session_id=? ORDER BY turn_no", (sid,)):
            t = self._turn(r)
            tag = f" _({t.phase})_" if t.phase else ""
            lines.append(f"**[T{t.turn_no}] {t.name or t.speaker}**{tag}: {t.text}")
            if t.flags:
                lines.append(f"> fact-check: {', '.join(t.flags)}")
            lines.append("")
        return "\n".join(lines)
