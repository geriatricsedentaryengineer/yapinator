"""In-process pub/sub event bus. All UIs (terminal printer, WebSocket clients) are subscribers."""
from __future__ import annotations

import asyncio
import time
from typing import Any


class EventBus:
    def __init__(self) -> None:
        self._subs: list[asyncio.Queue] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.audio_listeners = 0  # websocket clients that asked for audio frames

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def subscribe(self, maxsize: int = 5000) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize)
        self._subs.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subs:
            self._subs.remove(q)

    def publish(self, type_: str, **data: Any) -> None:
        ev = {"type": type_, "ts": time.time(), **data}
        for q in list(self._subs):
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                pass  # slow consumer: drop rather than stall the debate

    def publish_threadsafe(self, type_: str, **data: Any) -> None:
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(lambda: self.publish(type_, **data))
