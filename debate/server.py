"""Optional FastAPI server (--serve): the web UI (web/index.html at /), REST + WebSocket so web/TypeScript
clients can watch, listen (PCM16 audio frames) and control the same live debate the terminal is showing."""
# NOTE: no `from __future__ import annotations` here. FastAPI resolves endpoint parameter annotations at
# runtime from module globals; with postponed (string) annotations and locally imported types, `sock: WebSocket`
# and `cmd: Command` could not be resolved, so every WebSocket was closed and every POST returned 422
# (the web UI showed "offline"). This module is only imported with --serve, so importing FastAPI here is fine.
import asyncio
import contextlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from .orchestrator import Orchestrator


class Command(BaseModel):
    text: str


class Start(BaseModel):
    topic: str = ""
    resume: str = ""

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _row(m: Any) -> dict[str, Any]:
    return {"id": m.id, "type": m.mtype, "speaker": m.speaker, "owner": m.owner, "text": m.text, "quote": m.quote,
            "source_turn": m.source_turn, "status": m.status, "importance": round(float(m.importance), 1),
            "strength": round(float(m.strength), 3), "access_count": m.access_count, "empirical": bool(m.empirical),
            "targets": list(m.targets)}


def _safe(fn, default: Any = None) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001 - a stats panel must never take the API down
        return default


def memory_view(orch: Orchestrator) -> dict[str, Any]:
    """Everything the memory panel shows, as structured data (the /memory command prints the same as text)."""
    if not orch.sid:
        return {"session_id": None}
    mem = orch.mem
    rows = sorted(mem.cache.values(), key=lambda m: -m.id)
    shared = [_row(m) for m in rows if m.owner == "shared"]
    summaries = []
    for level in (0, 1):
        for sid_, lo, hi, text in _safe(lambda lv=level: orch.store.summaries(orch.sid, lv), []) or []:
            summaries.append({"level": level, "from_turn": lo, "to_turn": hi, "text": text})
    planner = getattr(orch, "planner", None)
    return {
        "session_id": orch.sid,
        "tiers": {
            "L0_working": {"turns": [t.turn_no for t in mem.working.turns], "tokens": _safe(mem.working.tokens, 0),
                           "pending_summary": len(mem.pending_evicted)},
            "L1_episodic": {"summaries": len(summaries)},
            "L2_semantic": {"records": len(shared)},
            "L3_store": {"total_records": len(mem.cache)},
        },
        "records": shared[:300],
        "summaries": summaries[-40:],
        "scoreboard": _safe(mem.scoreboard, {}),
        "notes": {k: [_row(m) for m in _safe(lambda k=k: mem.strategy_notes(k, limit=6), [])] for k in ("A", "B")},
        "challenges": {k: [_row(m) for m in _safe(lambda k=k: mem.open_challenges(k, limit=6), [])]
                       for k in ("A", "B")},
        "spent": {k: [{"text": t, "turns": n} for t, n in _safe(lambda k=k: mem.spent_arguments(k), [])]
                  for k in ("A", "B")},
        "overused_examples": _safe(planner.overused_examples, []) if planner else [],
        "stats": {
            "curator": dict(orch.curator.stats),
            "factcheck": dict(orch.factchecker.stats),
            "wikipedia": dict(orch.knowledge.stats, available=_safe(orch.knowledge.available, False),
                              breaker_trips=getattr(orch.knowledge, "trips", 0)),
            "stance": dict(orch.moderator.stance_stats),
            "planner": {"rejected_wrong_side": getattr(planner, "rejected_wrong_side", 0),
                        "rejected_overused": getattr(planner, "rejected_overused", 0)} if planner else {},
            "stale_jobs_dropped": getattr(orch.llm, "skipped", 0),
        },
    }


def params_view(orch: Orchestrator) -> dict[str, Any]:
    cfg = orch.cfg
    return {
        "debaters": {k: {"name": p.name, "side": p.side, "voice": p.voice, "speed": p.speed,
                         "max_words": p.max_words, "persona": p.persona, "anchor": p.stance_anchor,
                         "sampling": asdict(p.sampling)} for k, p in orch.profiles.items()},
        "curator": asdict(orch.util_sampling),
        "judge": asdict(orch.judge_sampling),
        "flags": {"tts": bool(orch.tts and orch.tts.enabled), "plan_turns": bool(getattr(cfg, "plan_turns", True)),
                  "show_thinking": bool(cfg.show_thinking), "wiki": bool(getattr(cfg, "wiki", True)),
                  "paused": not orch.unpaused.is_set()},
        "moderator_voice": getattr(cfg, "moderator_voice", ""),
    }


def agenda_view(orch: Orchestrator) -> dict[str, Any]:
    if not orch.sid:
        return {"session_id": None}
    m = orch.moderator
    return {"resolution": m.resolution, "definitions": m.definitions, "question": m.sub_question(),
            "phase": m.phase(), "round": m.rounds(), "pending": [q for _, q in m.pending()]}


def build_app(orch: Orchestrator) -> FastAPI:
    app = FastAPI(title="Infinite Debate", version="1.1")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/", response_class=HTMLResponse)
    async def index():
        page = WEB_DIR / "index.html"
        if page.exists():
            return FileResponse(page, media_type="text/html")
        return HTMLResponse("<h1>web/index.html not found</h1>", status_code=404)

    @app.get("/api/state")
    async def state() -> dict:
        snap = orch.snapshot()
        snap["awaiting_topic"] = awaiting_topic()
        return snap

    @app.get("/api/transcript")
    async def transcript(limit: int = 50) -> list:
        return orch.transcript(min(max(limit, 1), 1000)) if orch.sid else []

    @app.get("/api/memory")
    async def memory() -> dict:
        return memory_view(orch)

    @app.get("/api/params")
    async def params() -> dict:
        return params_view(orch)

    @app.get("/api/agenda")
    async def agenda() -> dict:
        return agenda_view(orch)

    @app.get("/api/sessions")
    async def sessions() -> list:
        return [{"id": s, "topic": t, "turns": n} for s, t, n in orch.store.list_sessions(50)]

    @app.get("/api/export", response_class=PlainTextResponse)
    async def export() -> str:
        return orch.store.export_markdown(orch.sid) if orch.sid else ""

    @app.get("/api/recall")
    async def recall(q: str, viewer: str = "A") -> list:
        if not orch.sid:
            return []
        rows = orch.mem.retrieve(q, viewer=viewer if viewer in ("A", "B") else "A")
        return [_row(m) for m in rows]

    def awaiting_topic() -> bool:
        fut = getattr(orch, "topic_future", None)
        return fut is not None and not fut.done()

    def start(topic: str = "", resume: str = "") -> bool:
        """Before the first session exists, the browser may supply the topic (or a session to resume)."""
        fut = getattr(orch, "topic_future", None)
        if fut is None or fut.done() or not (topic.strip() or resume.strip()):
            return False
        fut.set_result(("load", resume.strip()) if resume.strip() else ("topic", topic.strip()))
        return True

    def command(text: str) -> None:
        t = text.strip()
        if awaiting_topic():
            low = t.lower()
            if low.startswith("/load "):
                start(resume=t.split(maxsplit=1)[1])
            elif low.startswith("/topic "):
                start(topic=t.split(maxsplit=1)[1])
            elif t and not t.startswith("/"):
                start(topic=t)
            else:
                orch.bus.publish("system", level="warn", text="enter a debate topic first")
            return
        orch.submit(t)

    @app.post("/api/start")
    async def api_start(body: Start) -> dict:
        return {"ok": start(body.topic, body.resume)}

    @app.post("/api/command")
    async def api_command(cmd: Command) -> dict:
        command(cmd.text)
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        q = orch.bus.subscribe()
        opts = {"audio": False, "think": False}
        snap = orch.snapshot()
        snap["awaiting_topic"] = awaiting_topic()
        try:
            tr = orch.transcript(30) if orch.sid else []
        except Exception:  # noqa: BLE001
            tr = []
        await sock.send_text(json.dumps({"type": "hello", "state": snap, "transcript": tr}, default=str))

        async def pump() -> None:
            while True:
                ev = await q.get()
                if ev["type"] == "audio" and not opts["audio"]:
                    continue
                if ev["type"] == "think" and not opts["think"]:
                    continue
                await sock.send_text(json.dumps(ev, default=str))

        task = asyncio.create_task(pump())
        try:
            while True:
                msg = await sock.receive_json()
                if msg.get("type") == "command" and isinstance(msg.get("text"), str):
                    command(msg["text"])
                elif msg.get("type") == "start":
                    start(str(msg.get("topic", "")), str(msg.get("resume", "")))
                elif msg.get("type") == "subscribe":
                    want = bool(msg.get("audio", opts["audio"]))
                    if want != opts["audio"]:
                        orch.bus.audio_listeners += 1 if want else -1
                    opts["audio"] = want
                    opts["think"] = bool(msg.get("think", opts["think"]))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()
            orch.bus.unsubscribe(q)
            if opts["audio"]:
                orch.bus.audio_listeners -= 1

    return app


async def serve(orch: Orchestrator, host: str, port: int) -> None:
    import uvicorn

    class _Server(uvicorn.Server):  # leave Ctrl+C to the debate's pause handler
        def install_signal_handlers(self) -> None:
            pass

        @contextlib.contextmanager
        def capture_signals(self):
            yield

    server = _Server(uvicorn.Config(build_app(orch), host=host, port=port, log_level="warning"))
    shown = "localhost" if host in ("0.0.0.0", "::") else host
    orch.bus.publish("system", text=f"Web UI on http://{shown}:{port}/  (API /api/*, WebSocket ws://{shown}:{port}/ws)")
    await server.serve()
