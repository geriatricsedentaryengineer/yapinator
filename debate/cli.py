"""Print-based terminal interface: an event-bus subscriber that renders the debate, plus a
non-blocking stdin reader so the user can type commands while the debate keeps running."""
from __future__ import annotations

import asyncio
import signal
import sys
import threading
import time

from .config import AppConfig
from .events import EventBus
from .grounding import is_hard

R, B, D = "\033[0m", "\033[1m", "\033[2m"
COL = {"A": "\033[96m", "B": "\033[93m", "MOD": "\033[95m", "USER": "\033[92m"}
WARN, ERR = "\033[33m", "\033[31m"


def _p(*a: object, end: str = "\n") -> None:
    print(*a, end=end, flush=True)


async def printer(bus: EventBus, cfg: AppConfig) -> None:
    q = bus.subscribe()
    thinking_turn = None
    while True:
        ev = await q.get()
        t = ev["type"]
        sp = ev.get("speaker", "")
        c = COL.get(sp, "")
        if t == "session":
            _p(f"\n{B}{'=' * 78}{R}\n{B}RESOLUTION:{R} {ev['resolution']}")
            for d in ev.get("definitions") or []:
                _p(f"{D}  · {d}{R}")
            for k, d in ev["debaters"].items():
                _p(f"{COL[k]}{B}{d['name']}{R} [{d['side']}] — {d['anchor']}")
            _p(f"{D}session {ev['session_id']} · type /help for commands · Ctrl+C pauses{R}\n{B}{'=' * 78}{R}")
        elif t == "turn_start":
            thinking_turn = None
            side = f" [{ev['side']}]" if ev.get("side") else ""
            ph = f" {D}· {ev['phase']}{R}" if sp in ("A", "B") and ev.get("phase") else ""
            _p(f"\n{c}{B}[T{ev['turn_no']}] {ev['name']}{side}{R}{ph}")
        elif t == "think":
            if cfg.show_thinking:
                if thinking_turn != ev["turn_no"]:
                    thinking_turn = ev["turn_no"]
                    _p(f"{D}  (thinking) ", end="")
                _p(f"{D}{ev['text']}{R}", end="")
        elif t == "sentence":
            if thinking_turn is not None and cfg.show_thinking:
                _p(R)
                thinking_turn = -1
            mark = ""
            flags = ev.get("flags", [])
            bad = [f for f in flags if is_hard(f)]
            if bad:
                mark = f"{WARN}{D} ⟨fact-check: {', '.join(bad)}⟩{R}"
            elif any(f.startswith("date_corrected:") for f in flags):
                fx = "; ".join(f.split(":", 1)[1] for f in flags if f.startswith("date_corrected:"))
                mark = f"{D} ⟨date corrected: {fx}⟩{R}"
            elif "repaired_quote" in flags:
                mark = f"{D} ⟨quote corrected to exact words⟩{R}"
            elif "empirical_claim" in flags:
                mark = f"{D}⁽ᵘⁿᵛᵉʳⁱᶠⁱᵉᵈ⁾{R}"
            _p(f"{c}{ev['text']}{R}{mark}", end=" ")
        elif t == "turn_end":
            _p("")
            m = ev.get("meta") or {}
            if m.get("words"):
                _p(f"{D}  ⏱ first sentence {m.get('latency_first_sentence')}s · {m.get('words')} words · "
                   f"{m.get('total_s')}s total · reasoning {m.get('think_chars', 0)} chars"
                   f"{' · retried w/o CoT' if m.get('retried') else ''}{R}")
        elif t == "turn_cancelled":
            _p(f"\n{D}  [T{ev.get('turn_no')} interrupted — discarded]{R}")
        elif t == "phase":
            _p(f"\n{COL['MOD']}{D}── {ev['phase'].replace('_', ' ')} · {ev.get('question', '')}{R}")
        elif t == "moderation":
            who = f" → {ev['agent']}" if ev.get("agent") else ""
            if ev.get("kind") == "drift" and ev.get("turn_no"):
                who += f" (re T{ev['turn_no']})"
            what = ("early pivot to a new question" if ev["kind"] == "early_pivot" else
                    "repetition filter" if ev["kind"] == "dropped_repeats" else
                    f"private nudge ({ev['kind'].replace('_', ' ')})")
            ex = f": “{ev['example']}”" if ev.get("example") else ""
            _p(f"{D}  ⚑ moderator{who}: {what}{ex}{R}")
        elif t == "factcheck":
            _p(f"{WARN}  ✗ fact-check [T{ev['turn_no']}]: “{ev['claim']}” → {ev['correction']}{R}")
        elif t == "summary":
            _p(f"{D}  🧠 L{ev['level']} memory consolidated T{ev['from_turn']}–T{ev['to_turn']}{R}")
        elif t == "reflection":
            _p(f"{D}  🔒 {ev['agent']} updated private strategy notes{R}")
        elif t == "agenda":
            if ev.get("added"):
                _p(f"{D}  + {ev['added']} new sub-question(s) on the agenda{R}")
        elif t == "judge":
            r, names = ev.get("result") or {}, ev.get("names") or {}
            if not r:
                _p(f"{WARN}judge returned nothing{R}")
                continue
            _p(f"\n{B}⚖  JUDGE{R}")
            for k in ("A", "B"):
                s = r.get(k) or {}
                tot = sum(int(s.get(x, 0)) for x in ("responsiveness", "reasoning", "honesty", "novelty", "delivery"))
                _p(f"  {COL[k]}{names.get(k, k):<10}{R} resp {s.get('responsiveness')} · reas {s.get('reasoning')} · "
                   f"hon {s.get('honesty')} · nov {s.get('novelty')} · deliv {s.get('delivery')} = {B}{tot}/50{R}"
                   f"  {D}{s.get('comment', '')}{R}")
            w = r.get("round_winner")
            _p(f"  winner: {B}{names.get(w, w)}{R} · unresolved: {D}{r.get('key_unresolved', '')}{R}")
        elif t == "system":
            lvl = ev.get("level")
            col = ERR if lvl == "error" else WARN if lvl == "warn" else D
            _p(f"{col}» {ev['text']}{R}")


def start_stdin_reader(loop: asyncio.AbstractEventLoop, submit) -> None:
    def reader() -> None:
        for line in sys.stdin:
            loop.call_soon_threadsafe(submit, line.rstrip("\n"))
    threading.Thread(target=reader, daemon=True, name="stdin").start()


def install_sigint(loop: asyncio.AbstractEventLoop, submit, bus: EventBus) -> None:
    """Ctrl+C once = pause (barge-in point: type a question or /set ...). Twice within 2 s = quit."""
    last = [0.0]

    def on_sigint(*_: object) -> None:
        now = time.monotonic()
        if now - last[0] < 2.0:
            submit("/stop")
        else:
            submit("/pause")
            bus.publish("system", text="paused — type a command or question, /play to resume, Ctrl+C again to quit")
        last[0] = now

    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
    except (NotImplementedError, RuntimeError):  # Windows
        signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(on_sigint))
