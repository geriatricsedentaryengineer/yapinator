"""In-process MLX inference engine for Apple silicon (M-series, tuned for M5 Pro).

Why in-process MLX instead of a vLLM-style server here:
  * Workload = ONE live debater stream + short background memory jobs. Continuous batching only pays
    off with many concurrent requests; for 1-2 streams it adds scheduler/HTTP overhead per token.
  * Apple silicon decode is memory-bandwidth bound: a single well-fed stream already saturates it.
  * MLX is Apple's native framework (unified memory, zero-copy, M5 GPU Neural Accelerators for prefill).

Design:
  * One dedicated GPU worker thread owns every MLX call (no cross-thread Metal contention).
  * Priority scheduling: debater turns (0) > interactive (1) > background memory jobs (2).
    Background jobs are *cooperatively preempted* between tokens the moment a debater turn arrives,
    then transparently re-run - so barge-in latency never waits behind the curator.
  * Per-slot KV prompt caches (A, B, util): the longest common token prefix with the slot's previous
    prompt is reused (static system prompt + persona -> skipped prefill), the rest is trimmed.
  * Optional speculative decoding with a small draft model.
  * Same async API as llm.LLMPool (stream_chat / complete / complete_json), so the rest of the
    engine (agents, curator, moderator) is unchanged.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import itertools
import json
import logging
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .config import AppConfig, Sampling
import numpy as np

from .llm import JobSkipped, LLMError, ThinkSplitter, extract_json

log = logging.getLogger("mlx_engine")

# 0 debater turn / planner · 1 interactive (framing, judge) · 2 memory extraction, stance check
# 3 summaries, reflection, agenda · 4 world-fact check (most expendable)
PRIO_DEBATER, PRIO_INTERACTIVE, PRIO_BACKGROUND, PRIO_LOW, PRIO_IDLE = 0, 1, 2, 3, 4
_CJK = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\ufffd]")


class _Ban:
    """Hard-bans CJK / full-width / partial-UTF-8 tokens for English debates. Repetition penalties push Qwen
    off its preferred English tokens, and it escapes into Chinese synonyms ("German革命", "193０s")."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.bias = None

    def __call__(self, tokens, logits):
        import mlx.core as mx
        n = logits.shape[-1]
        if self.bias is None or self.bias.shape[-1] != n:
            b = np.zeros((n,), dtype=np.float32)
            b[[i for i in self.ids if i < n]] = -1e4
            self.bias = mx.array(b).astype(logits.dtype)
        return logits + self.bias


@dataclass
class SlotView:
    """Mirrors llm.Endpoint for /status."""
    base_url: str
    inflight: int = 0


class _PresencePenalty:
    """OpenAI-style presence penalty over *generated* tokens only (prompt tokens are not penalised,
    so debaters can still use the opponent's words)."""

    def __init__(self, penalty: float) -> None:
        self.penalty = penalty
        self.first = True
        self.ids: list[int] = []
        self.idset: set[int] = set()

    def __call__(self, tokens, logits):
        import mlx.core as mx
        if self.first:          # first call = logits for the first generated token
            self.first = False
            return logits
        t = int(tokens[-1].item())
        if t not in self.idset:
            self.idset.add(t)
            self.ids.append(t)
        idx = mx.array(self.ids)
        logits[:, idx] = logits[:, idx] - self.penalty
        return logits


class _DRY:
    """DRY ("Don't Repeat Yourself") sequence penalty (p-e-w, text-generation-webui / llama.cpp), applied
    against recent debate turns + the tokens generated so far. When the last k generated tokens already
    occurred in that history, the token that followed them there gets penalty mult * base^(k - allowed).
    Unlike repetition/presence penalties it leaves single common words alone and only blocks copying runs."""
    SEP = -1

    def __init__(self, history: list[list[int]], mult: float, base: float, allowed: int,
                 max_match: int = 48, cap: float = 60.0, word_start: set | None = None) -> None:
        self.mult, self.base, self.allowed, self.max_match, self.cap = mult, base, allowed, max_match, cap
        # Only word-initial tokens are penalised: penalising a word-continuation piece breaks words in half
        # ("a relic, or a sha—a term ..."). The copy is still blocked at the next word boundary.
        self.word_start = word_start
        self.seq: list[int] = []
        for ids in history:
            self.seq.extend(ids)
            self.seq.append(self.SEP)
        self.base_len = len(self.seq)
        self._index()
        self.first = True

    def _index(self) -> None:
        self.pos: dict[int, list[int]] = {}
        for i, t in enumerate(self.seq):
            self.pos.setdefault(t, []).append(i)

    def reset_generated(self) -> None:
        """Called when </think> passes: the spoken answer may reuse wording from its own reasoning draft."""
        self.seq = self.seq[: self.base_len]
        self._index()

    def __call__(self, tokens, logits):
        import mlx.core as mx
        if self.first:                    # logits for the first generated token: nothing generated yet
            self.first = False
            return logits
        t = int(tokens[-1].item())
        self.pos.setdefault(t, []).append(len(self.seq))
        self.seq.append(t)
        n = len(self.seq)
        pen: dict[int, float] = {}
        for i in self.pos.get(t, [])[:-1]:
            k = 1
            while k < self.max_match and i - k >= 0 and self.seq[i - k] != self.SEP \
                    and self.seq[i - k] == self.seq[n - 1 - k]:
                k += 1
            if k >= self.allowed and i + 1 < n - 1:
                nxt = self.seq[i + 1]
                if nxt != self.SEP and (self.word_start is None or nxt in self.word_start):
                    p = min(self.cap, self.mult * self.base ** (k - self.allowed))
                    if p > pen.get(nxt, 0.0):
                        pen[nxt] = p
        if pen:
            idx = mx.array(list(pen.keys()))
            logits[:, idx] = logits[:, idx] - mx.array(list(pen.values())).astype(logits.dtype)
        return logits


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    messages: list = field(compare=False, default_factory=list)
    sampling: Sampling = field(compare=False, default_factory=Sampling)
    slot: str = field(compare=False, default="util")
    model_key: str = field(compare=False, default="util")
    stream: bool = field(compare=False, default=False)
    preemptible: bool = field(compare=False, default=False)
    out: Any = field(compare=False, default=None)         # asyncio.Queue
    loop: Any = field(compare=False, default=None)
    cancelled: threading.Event = field(compare=False, default_factory=threading.Event)
    attempts: int = field(compare=False, default=0)
    stop: bool = field(compare=False, default=False)
    dry_texts: list = field(compare=False, default_factory=list)
    valid: Any = field(compare=False, default=None)        # callable -> False = result no longer useful

    def emit(self, kind: str, val: Any) -> None:
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.out.put_nowait, (kind, val))


@dataclass
class _Slot:
    model_key: str
    cache: list
    tokens: list[int]


class MLXEngine:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.q: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._ready: cf.Future = cf.Future()
        self.models: dict[str, tuple[Any, Any]] = {}
        self.draft = None
        self.slots: dict[str, _Slot] = {}
        self._ban_ids: dict[int, list[int]] = {}          # id(tokenizer) -> banned token ids
        self._word_start: dict[int, set[int]] = {}        # id(tokenizer) -> tokens that begin a new word
        self.skipped = 0
        self.stats: dict[str, dict[str, float]] = {}
        self._thread: threading.Thread | None = None
        separate_util = bool(cfg.util_model) and cfg.util_model != cfg.main_model
        self.endpoints = [SlotView(f"mlx://{cfg.main_model}")]
        if separate_util:
            self.endpoints.append(SlotView(f"mlx://{cfg.util_model}"))

    # ---------------------------------------------------------------- lifecycle
    async def init(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="mlx-gpu-worker")
        self._thread.start()
        try:
            await asyncio.wrap_future(self._ready)
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"failed to load MLX model(s): {e}") from e

    def describe(self) -> str:
        util = self.cfg.util_model if len(self.endpoints) > 1 else "(same as main)"
        d = f" + draft {self.cfg.draft_model}" if self.cfg.draft_model else ""
        return f"MLX in-process · main {self.cfg.main_model}{d} · util {util}"

    async def close(self) -> None:
        self.q.put(_Job(priority=-1, seq=next(self._seq), stop=True))

    # ---------------------------------------------------------------- GPU worker thread
    def _load(self) -> None:
        import mlx.core as mx
        from mlx_lm import load
        t0 = time.perf_counter()
        main = load(self.cfg.main_model)[:2]
        self.models["main"] = main
        if len(self.endpoints) > 1:
            self.models["util"] = load(self.cfg.util_model)[:2]
        else:
            self.models["util"] = main
        if self.cfg.draft_model:
            self.draft = load(self.cfg.draft_model)[0]
        for key in ("main", "util"):
            tok = self.models[key][1]
            if id(tok) not in self._word_start:
                ban, ws = self._vocab_info(tok)
                self._word_start[id(tok)] = ws
                if getattr(self.cfg, "language", "en") == "en":
                    self._ban_ids[id(tok)] = ban
        # warm-up: compile Metal kernels so the first real turn is not slow
        for key in dict.fromkeys(("main", "util")):
            self._generate_once(key, [{"role": "user", "content": "Say OK."}],
                                Sampling(temperature=0.0, max_tokens=4, think=False), slot=f"_warm_{key}")
        self.slots = {k: v for k, v in self.slots.items() if not k.startswith("_warm")}
        log.info("MLX models ready in %.1fs (peak mem %.2f GB)", time.perf_counter() - t0,
                 getattr(mx, "get_peak_memory", lambda: 0)() / 1e9)

    @staticmethod
    def _vocab_info(tok: Any) -> tuple[list[int], set[int]]:
        """One pass over the vocabulary: (CJK/full-width/partial-UTF-8 ids to ban, word-initial ids)."""
        try:
            n = len(tok.get_vocab())
        except Exception:  # noqa: BLE001
            n = getattr(tok, "vocab_size", 0)
        special = set(getattr(tok, "all_special_ids", []) or [])
        ids = list(range(n))
        try:
            texts = tok.batch_decode([[i] for i in ids])
        except Exception:  # noqa: BLE001
            texts = [tok.decode([i]) for i in ids]
        ban = [i for i, t in zip(ids, texts) if i not in special and _CJK.search(t)]
        word_start = {i for i, t in zip(ids, texts) if t[:1] in (" ", "\n", "\t")}
        return ban, word_start

    def _run(self) -> None:
        try:
            self._load()
            self._ready.set_result(True)
        except Exception as e:  # noqa: BLE001
            self._ready.set_exception(e)
            return
        while True:
            job: _Job = self.q.get()
            if job.stop:
                break
            if job.cancelled.is_set():
                continue
            if job.valid is not None and not job.valid():
                self.skipped += 1
                job.emit("skipped", None)      # stale background work: drop instead of running it late
                continue
            try:
                preempted = self._execute(job)
            except Exception as e:  # noqa: BLE001
                log.exception("generation failed")
                self.slots.pop(job.slot, None)
                job.emit("error", f"{type(e).__name__}: {e}")
                continue
            if preempted:
                job.attempts += 1
                self.q.put(job)  # same priority/seq: resumes right after the urgent job

    def _higher_waiting(self, prio: int) -> bool:
        with self.q.mutex:
            return bool(self.q.queue) and self.q.queue[0].priority < prio

    def _prompt_ids(self, tok: Any, messages: list[dict], think: bool) -> list[int]:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=think)
        return list(tok.encode(text, add_special_tokens=False))

    def _make_cache(self, model_key: str) -> list:
        from mlx_lm.models.cache import make_prompt_cache
        model = self.models[model_key][0]
        cache = make_prompt_cache(model, max_kv_size=self.cfg.max_kv_size)
        if model_key == "main" and self.draft is not None:
            cache += make_prompt_cache(self.draft, max_kv_size=self.cfg.max_kv_size)
        return cache

    @staticmethod
    def _trim_to(cache: list, target: int) -> bool:
        """Trim every layer cache back to exactly `target` tokens. False if impossible."""
        for c in cache:
            trimmable = getattr(c, "is_trimmable", None)
            off = getattr(c, "offset", None)
            if trimmable is None or not trimmable() or off is None or off < target:
                return False
        for c in cache:
            extra = c.offset - target
            if extra > 0:
                c.trim(extra)
        return True

    @staticmethod
    def _continue_feed(cache: list, full: list[int]) -> list[int] | None:
        """Trim the cache to the longest prefix of `full` it already holds; return the tokens still to feed."""
        offs = []
        for c in cache:
            trimmable = getattr(c, "is_trimmable", None)
            off = getattr(c, "offset", None)
            if trimmable is None or not trimmable() or off is None:
                return None
            offs.append(off)
        common = min(min(offs), len(full) - 1)
        for c in cache:
            if c.offset > common:
                c.trim(c.offset - common)
        return full[common:]

    def _sampler(self, s: Sampling, tok: Any = None, dry_texts: list | None = None):
        ban = self._ban_ids.get(id(tok)) if tok is not None else None
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        try:
            sampler = make_sampler(temp=s.temperature, top_p=s.top_p, min_p=s.min_p, top_k=max(0, s.top_k))
        except TypeError:  # older mlx-lm without top_k
            sampler = make_sampler(temp=s.temperature, top_p=s.top_p, min_p=s.min_p)
        procs = make_logits_processors(
            repetition_penalty=s.repetition_penalty if abs(s.repetition_penalty - 1.0) > 1e-6 else None,
            repetition_context_size=64)
        if s.presence_penalty:
            procs = list(procs or []) + [_PresencePenalty(s.presence_penalty)]
        if dry_texts and tok is not None and s.dry_multiplier > 0:
            hist = [list(tok.encode(t, add_special_tokens=False)) for t in dry_texts if t]
            procs = list(procs or []) + [_DRY(hist, s.dry_multiplier, s.dry_base, s.dry_allowed_length,
                                              word_start=self._word_start.get(id(tok)))]
        if ban:
            procs = list(procs or []) + [_Ban(ban)]
        return sampler, procs

    def _generate_once(self, model_key: str, messages: list[dict], s: Sampling, slot: str) -> str:
        job = _Job(priority=0, seq=-1, messages=messages, sampling=s, slot=slot, model_key=model_key)
        parts: list[str] = []
        job.emit = lambda kind, val: parts.append(val if kind == "result" else "")  # type: ignore[method-assign]
        self._execute(job)
        return "".join(parts)

    def _execute(self, job: _Job) -> bool:
        import mlx.core as mx
        from mlx_lm import stream_generate
        model, tok = self.models[job.model_key]
        s = job.sampling
        ids = self._prompt_ids(tok, job.messages, s.think)
        # ---- prefix-cache reuse
        slot = self.slots.pop(job.slot, None)
        cache, feed = None, ids
        if slot is not None and slot.model_key == job.model_key and slot.tokens:
            lim, common = min(len(slot.tokens), len(ids) - 1), 0
            while common < lim and slot.tokens[common] == ids[common]:
                common += 1
            if common >= self.cfg.min_prefix_reuse and self._trim_to(slot.cache, common):
                cache, feed = slot.cache, ids[common:]
        if cache is None:
            cache = self._make_cache(job.model_key)
        reused = len(ids) - len(feed)
        if s.seed >= 0:
            mx.random.seed(s.seed)
        sampler, procs = self._sampler(s, tok, job.dry_texts)
        kwargs: dict[str, Any] = dict(max_tokens=s.max_tokens, sampler=sampler, logits_processors=procs,
                                      prompt_cache=cache, prefill_step_size=self.cfg.prefill_step_size)
        if job.model_key == "main" and self.draft is not None:
            kwargs.update(draft_model=self.draft, num_draft_tokens=self.cfg.num_draft_tokens)
        t0 = time.perf_counter()
        st = {"ttft": None, "last": None, "parts": [], "preempted": False, "gen": []}
        budget = s.think_budget if (s.think and s.think_budget > 0) else 0
        in_think, think_txt, forced = s.think, "", False

        def consume(gen_iter, track_think: bool, cur_procs: list | None = None) -> bool:
            """Stream tokens; returns True if stopped because the thinking budget was hit."""
            nonlocal in_think, think_txt
            for r in gen_iter:
                st["last"] = r
                st["gen"].append(r.token)
                if st["ttft"] is None:
                    st["ttft"] = time.perf_counter() - t0
                if r.text:
                    if job.stream:
                        job.emit("chunk", r.text)
                    else:
                        st["parts"].append(r.text)
                    if track_think and in_think:
                        think_txt += r.text
                        if "</think>" in think_txt:
                            in_think = False
                            for pr in cur_procs or []:
                                if isinstance(pr, _DRY):
                                    pr.reset_generated()
                if job.cancelled.is_set():
                    return False
                # preempt only early in a job: restarting a nearly-finished job wastes more than it saves
                if (job.preemptible and job.attempts < 3 and len(st["gen"]) < 0.4 * max(1, s.max_tokens)
                        and self._higher_waiting(job.priority)):
                    st["preempted"] = True
                    return False
                if budget and track_think and in_think and len(st["gen"]) >= budget:
                    return True
            return False

        forced = consume(stream_generate(model, tok, feed, **kwargs), track_think=s.think, cur_procs=procs)
        if forced and not job.cancelled.is_set():
            # Budget forcing (s1, arXiv:2501.19393): close the reasoning and continue from the SAME KV cache.
            close = "\n\nI have enough to go on; time to speak.\n</think>\n\n"
            if job.stream:
                job.emit("chunk", close)
            else:
                st["parts"].append(close)
            full = ids + st["gen"] + list(tok.encode(close, add_special_tokens=False))
            feed2 = self._continue_feed(cache, full)
            if feed2 is None:
                cache = self._make_cache(job.model_key)
                feed2 = full
            sampler2, procs2 = self._sampler(s, tok, job.dry_texts)
            kwargs2 = dict(kwargs, sampler=sampler2, logits_processors=procs2, prompt_cache=cache,
                           max_tokens=max(320, s.max_tokens - len(st["gen"])))
            in_think = False
            consume(stream_generate(model, tok, feed2, **kwargs2), track_think=False)
        ttft, last, parts, preempted = st["ttft"], st["last"], st["parts"], st["preempted"]
        # ---- keep the KV of the prompt only (generated tokens are re-rendered differently next time)
        if self._trim_to(cache, len(ids)):
            self.slots[job.slot] = _Slot(job.model_key, cache, ids)
        if last is not None:
            self.stats[job.slot] = {"forced_think_close": forced,
                "prompt_tokens": len(ids), "reused_prefix": reused, "ttft_s": round(ttft or 0, 3),
                "prefill_tps": round(getattr(last, "prompt_tps", 0.0), 1),
                "decode_tps": round(getattr(last, "generation_tps", 0.0), 1),
                "gen_tokens": getattr(last, "generation_tokens", 0),
                "peak_gb": round(getattr(last, "peak_memory", 0.0), 2)}
        if preempted:
            return True
        if job.stream:
            job.emit("done", None)
        else:
            job.emit("result", "".join(parts))
        return False

    # ---------------------------------------------------------------- async API (LLMPool-compatible)
    def _submit(self, messages: list[dict], sampling: Sampling, pin: int | None, stream: bool,
                priority: int, preemptible: bool, slot: str | None = None,
                dry_texts: list | None = None, valid: Any = None) -> _Job:
        slot = slot or (("A", "B")[pin % 2] if pin is not None else "util")
        model_key = "main" if pin is not None else "util"
        job = _Job(priority=priority, seq=next(self._seq), messages=messages, sampling=sampling.copy(),
                   slot=slot, model_key=model_key, stream=stream, preemptible=preemptible,
                   out=asyncio.Queue(), loop=asyncio.get_running_loop(), dry_texts=list(dry_texts or []),
                   valid=valid)
        self._view(model_key).inflight += 1
        self.q.put(job)
        return job

    def _view(self, model_key: str) -> SlotView:
        return self.endpoints[1] if (model_key == "util" and len(self.endpoints) > 1) else self.endpoints[0]

    async def stream_chat(self, messages: list[dict], sampling: Sampling, pin: int | None = None,
                          dry_context: list[str] | None = None) -> AsyncIterator[tuple[str, str]]:
        job = self._submit(messages, sampling, pin, stream=True,
                           priority=PRIO_DEBATER if pin is not None else PRIO_INTERACTIVE, preemptible=False,
                           dry_texts=dry_context)
        splitter = ThinkSplitter(expect_think=sampling.think)
        try:
            while True:
                kind, val = await job.out.get()
                if kind == "chunk":
                    for k, t in splitter.feed(val):
                        yield (k, t)
                elif kind == "error":
                    raise LLMError(val)
                else:
                    break
            for k, t in splitter.flush():
                yield (k, t)
        finally:
            job.cancelled.set()      # aclose()/cancel -> GPU worker stops at the next token
            self._view(job.model_key).inflight -= 1

    async def complete(self, messages: list[dict], sampling: Sampling, pin: int | None = None,
                       response_format: dict | None = None, priority: int = PRIO_BACKGROUND,
                       slot: str | None = None, valid: Any = None) -> str:
        job = self._submit(messages, sampling, pin, stream=False, priority=priority,
                           preemptible=priority >= PRIO_BACKGROUND, slot=slot, valid=valid)
        try:
            kind, val = await job.out.get()
        finally:
            job.cancelled.set()
            self._view(job.model_key).inflight -= 1
        if kind == "error":
            raise LLMError(val)
        if kind == "skipped":
            raise JobSkipped("stale")
        return re.sub(r"<think>.*?</think>", "", val or "", flags=re.S).replace("</think>", "").strip()

    async def complete_json(self, messages: list[dict], schema: dict, sampling: Sampling,
                            name: str = "output", pin: int | None = None, slot: str | None = None,
                            priority: int | None = None, valid: Any = None) -> dict | None:
        """MLX has no grammar-constrained decoding built in: schema-in-prompt, non-thinking, greedy retry.
        Downstream verification (curator span checks) still rejects anything ungrounded."""
        hint = ("\n\nRespond with ONE JSON object only — no prose, no code fences — conforming to this "
                "JSON Schema:\n" + json.dumps(schema, separators=(",", ":")))
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] += hint
        else:
            msgs.insert(0, {"role": "system", "content": hint.strip()})
        s = sampling.copy()
        s.think = False
        prio = priority if priority is not None else (PRIO_INTERACTIVE if pin is not None else PRIO_BACKGROUND)
        out = extract_json(await self.complete(msgs, s, pin=pin, priority=prio, slot=slot, valid=valid))
        if out is None:
            s.temperature = 0.0
            out = extract_json(await self.complete(msgs, s, pin=pin, priority=prio, slot=slot, valid=valid))
        return out


def make_llm(cfg: AppConfig):
    """Backend factory used by the orchestrator."""
    if cfg.backend == "mlx":
        return MLXEngine(cfg)
    from .llm import LLMPool
    return LLMPool(cfg.endpoints, cfg.api_key, cfg.request_timeout)
