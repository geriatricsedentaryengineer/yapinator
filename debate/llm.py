"""Async client for OpenAI-compatible servers (--backend http: vllm-metal, vllm-mlx, mlx_lm.server, llama-server).
Also hosts ThinkSplitter / extract_json shared with the in-process MLX engine.

- SSE streaming with reasoning/answer separation (server-side reasoning parser OR inline <think> tags).
- Endpoint pool: optional pinning of agents to endpoints, utility calls go to the least-loaded one.
- JSON-schema constrained decoding for the memory curator (no free-form parsing failures).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from .config import Sampling


class LLMError(RuntimeError):
    pass


class JobSkipped(LLMError):
    """A background job was dropped because its result would arrive too late to be useful."""


@dataclass
class Endpoint:
    base_url: str
    model: str = ""
    flavor: str = "vllm"   # "vllm" | "llamacpp"
    inflight: int = 0


class ThinkSplitter:
    """Incrementally separates <think>…</think> reasoning from the spoken answer.

    Handles: tags split across chunks; templates that pre-open <think> in the prompt
    (only </think> is emitted); servers that already strip reasoning into a separate field."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, expect_think: bool) -> None:
        self.mode = "unknown" if expect_think else "answer"
        self.buf = ""
        self.server_parses_reasoning = False

    def _holdback(self, tag: str) -> int:
        k = self.buf.rfind("<")
        if k != -1 and len(self.buf) - k < len(tag) and tag.startswith(self.buf[k:]):
            return k
        return len(self.buf)

    def feed(self, text: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self.buf += text
        while True:
            if self.mode == "unknown":
                if self.server_parses_reasoning:
                    self.mode = "answer"
                    continue
                i, j = self.buf.find(self.OPEN), self.buf.find(self.CLOSE)
                if j != -1 and (i == -1 or j < i):
                    out.append(("think", self.buf[:j]))
                    self.buf = self.buf[j + len(self.CLOSE):]
                    self.mode = "answer"
                    continue
                if i != -1:
                    if self.buf[:i].strip():
                        out.append(("answer", self.buf[:i]))
                    self.buf = self.buf[i + len(self.OPEN):]
                    self.mode = "think"
                    continue
                break
            if self.mode == "think":
                j = self.buf.find(self.CLOSE)
                if j != -1:
                    out.append(("think", self.buf[:j]))
                    self.buf = self.buf[j + len(self.CLOSE):]
                    self.mode = "answer"
                    continue
                k = self._holdback(self.CLOSE)
                if k:
                    out.append(("think", self.buf[:k]))
                    self.buf = self.buf[k:]
                break
            # answer mode
            i = self.buf.find(self.OPEN)
            if i != -1:
                out.append(("answer", self.buf[:i]))
                self.buf = self.buf[i + len(self.OPEN):]
                self.mode = "think"
                continue
            self.buf = self.buf.replace(self.CLOSE, "")
            k = self._holdback(self.OPEN)
            if k:
                out.append(("answer", self.buf[:k]))
                self.buf = self.buf[k:]
            break
        return [(a, b) for a, b in out if b]

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        if not rest:
            return []
        return [("think" if self.mode == "think" else "answer", rest)]


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def extract_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for cand in (text, *(_JSON_OBJ.findall(text) or [])):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class LLMPool:
    def __init__(self, urls: list[str], api_key: str = "EMPTY", timeout: float = 600.0) -> None:
        self.endpoints = [Endpoint(u.rstrip("/")) for u in urls]
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=15.0),
            headers={"Authorization": f"Bearer {api_key}"},
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    async def init(self) -> None:
        for ep in self.endpoints:
            try:
                r = await self.client.get(ep.base_url + "/models")
                r.raise_for_status()
            except Exception as e:  # noqa: BLE001
                raise LLMError(f"cannot reach LLM server at {ep.base_url}: {e}") from e
            data = r.json().get("data") or []
            if not data:
                raise LLMError(f"{ep.base_url} serves no models")
            ep.model = data[0]["id"]
            owner = str(data[0].get("owned_by", "")).lower()
            ep.flavor = "llamacpp" if ("llama" in owner and "vllm" not in owner) else "vllm"

    def describe(self) -> str:
        return ", ".join(f"{e.base_url} [{e.flavor}:{e.model}]" for e in self.endpoints)

    def pick(self, pin: int | None = None) -> Endpoint:
        if pin is not None and len(self.endpoints) > 1:
            return self.endpoints[pin % len(self.endpoints)]
        return min(self.endpoints, key=lambda e: e.inflight)

    async def close(self) -> None:
        await self.client.aclose()

    async def _sse(self, ep: Endpoint, payload: dict) -> AsyncIterator[tuple[str, str]]:
        """Raw SSE deltas: ("reasoning", txt) from a server-side parser, ("content", txt) otherwise."""
        async with self.client.stream("POST", ep.base_url + "/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")[:500]
                raise LLMError(f"HTTP {resp.status_code} from {ep.base_url}: {body}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if r:
                    yield ("reasoning", r)
                c = delta.get("content")
                if c:
                    yield ("content", c)

    async def stream_chat(self, messages: list[dict], sampling: Sampling, pin: int | None = None,
                          dry_context: list[str] | None = None) -> AsyncIterator[tuple[str, str]]:
        """Yields ("think", text) and ("answer", text) chunks. Cancellation closes the HTTP stream,
        which aborts generation server-side (frees the KV cache immediately).
        Thinking budget: once reasoning exceeds sampling.think_budget (~4 chars/token), the stream is closed
        and generation continues from an assistant prefix "<think>…</think>" (continue_final_message), so the
        answer is never starved by an over-long chain of thought (budget forcing, arXiv:2501.19393).
        DRY: llama.cpp applies it natively to the whole context (see Sampling.payload); `dry_context` is
        accepted for API parity with the MLX engine and is otherwise unused here."""
        ep = self.pick(pin)
        ep.inflight += 1
        payload = {"model": ep.model, "messages": messages, "stream": True, **sampling.payload(ep.flavor)}
        splitter = ThinkSplitter(expect_think=sampling.think)
        budget_chars = sampling.think_budget * 4 if (sampling.think and sampling.think_budget > 0) else 0
        reasoning, answered, forced = "", False, False
        try:
            stream = self._sse(ep, payload)
            try:
                async for kind, txt in stream:
                    if kind == "reasoning":
                        splitter.server_parses_reasoning = True
                        reasoning += txt
                        yield ("think", txt)
                    else:
                        for k, t in splitter.feed(txt):
                            if k == "think":
                                reasoning += t
                            else:
                                answered = True
                            yield (k, t)
                    if budget_chars and not answered and len(reasoning) > budget_chars:
                        forced = True
                        break
            finally:
                await stream.aclose()
            if not forced:
                for k, t in splitter.flush():
                    yield (k, t)
                return
            yield ("think", "\n[thinking budget reached]\n")
            prefix = "<think>\n" + reasoning.strip() + "\n\nI have enough to go on; time to speak.\n</think>\n\n"
            cont = dict(payload, messages=messages + [{"role": "assistant", "content": prefix}],
                        add_generation_prompt=False, continue_final_message=True,
                        max_tokens=max(320, sampling.max_tokens - len(reasoning) // 4))
            try:
                async for k, t in self._continued(ep, cont):
                    yield (k, t)
            except LLMError:  # server without continue_final_message: answer directly, no CoT
                nothink = sampling.copy()
                nothink.think = False
                fb = {"model": ep.model, "messages": messages, "stream": True, **nothink.payload(ep.flavor)}
                async for k, t in self._continued(ep, fb):
                    yield (k, t)
        finally:
            ep.inflight -= 1

    async def _continued(self, ep: Endpoint, payload: dict) -> AsyncIterator[tuple[str, str]]:
        sp = ThinkSplitter(expect_think=False)
        stream = self._sse(ep, payload)
        try:
            async for kind, txt in stream:
                if kind == "content":
                    for k, t in sp.feed(txt):
                        yield ("answer", t) if k == "answer" else ("think", t)
        finally:
            await stream.aclose()
        for k, t in sp.flush():
            yield (k, t)

    async def complete(self, messages: list[dict], sampling: Sampling, pin: int | None = None,
                       response_format: dict | None = None, priority: int | None = None,
                       slot: str | None = None, valid=None) -> str:
        # priority/slot: accepted for API parity with the MLX engine (servers schedule on their own)
        if valid is not None and not valid():
            raise JobSkipped("stale")
        ep = self.pick(pin)
        ep.inflight += 1
        payload: dict[str, Any] = {"model": ep.model, "messages": messages, "stream": False,
                                   **sampling.payload(ep.flavor)}
        if response_format is not None:
            payload["response_format"] = response_format
        try:
            r = await self.client.post(ep.base_url + "/chat/completions", json=payload)
            if r.status_code != 200:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
            msg = r.json()["choices"][0]["message"]
            text = msg.get("content") or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).replace("</think>", "").strip()
        finally:
            ep.inflight -= 1

    async def complete_json(self, messages: list[dict], schema: dict, sampling: Sampling,
                            name: str = "output", pin: int | None = None, slot: str | None = None,
                            priority: int | None = None, valid=None) -> dict | None:
        """Grammar-constrained JSON (xgrammar in vLLM / GBNF in llama.cpp); falls back to lenient parse."""
        rf = {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
        try:
            text = await self.complete(messages, sampling, pin=pin, response_format=rf, valid=valid)
        except JobSkipped:
            raise
        except LLMError:
            text = await self.complete(messages, sampling, pin=pin, valid=valid)
        return extract_json(text)
