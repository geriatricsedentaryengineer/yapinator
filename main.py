#!/usr/bin/env python3
"""Infinite Debate — macOS / Apple silicon edition (MLX).

  python main.py --topic "Should cities ban private cars?"            # balanced preset (Qwen3-8B-4bit)
  python main.py --preset fast --topic "..."                           # Qwen3-4B-4bit, lowest latency
  python main.py --resume 20261112-101500-ab12cd
  python main.py --backend http --endpoints http://localhost:8000/v1   # use vllm-metal / mlx_lm.server instead
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from debate.cli import install_sigint, printer, start_stdin_reader
from debate.config import PRESETS, AppConfig, default_profiles
from debate.llm import LLMError
from debate.orchestrator import Orchestrator


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Infinite two-agent debate")
    ap.add_argument("--topic", help="debate topic (prompted if omitted)")
    ap.add_argument("--resume", help="resume a saved session id")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="balanced",
                    help="model sizes: quality (8B-8bit) | balanced (8B-4bit) | fast (4B-4bit) | tiny (1.7B-4bit)")
    ap.add_argument("--backend", choices=["mlx", "http"], default="mlx")
    ap.add_argument("--model", default=None, help="override debater model (MLX repo id)")
    ap.add_argument("--util-model", default=None, help="override curator/moderator model ('same' = reuse main)")
    ap.add_argument("--draft-model", default=None, help="speculative decoding draft, e.g. mlx-community/Qwen3-0.6B-4bit")
    ap.add_argument("--max-kv", type=int, default=None, help="cap KV cache tokens per slot (low-memory Macs)")
    ap.add_argument("--endpoints", default="http://localhost:8000/v1", help="--backend http only")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--db", default="debates.sqlite")
    ap.add_argument("--no-tts", action="store_true", help="disable text-to-speech")
    ap.add_argument("--tts-backend", choices=["mlx", "torch"], default="mlx")
    ap.add_argument("--audio-out", default=None, help="archive every spoken sentence as WAV here")
    ap.add_argument("--no-pacing", action="store_true", help="no audio device: do not pace turns to audio duration")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--show-thinking", action="store_true")
    ap.add_argument("--no-wiki", action="store_true", help="offline: no Wikipedia fact grounding")
    ap.add_argument("--no-think", action="store_true", help="disable chain-of-thought for both debaters")
    ap.add_argument("--judge-every", type=int, default=0, help="auto-judge every N rounds (0 = only /judge)")
    ap.add_argument("--name-a", default=None)
    ap.add_argument("--name-b", default=None)
    ap.add_argument("--voice-a", default=None)
    ap.add_argument("--voice-b", default=None)
    ap.add_argument("--words", type=int, default=None, help="max words per turn for both debaters")
    ap.add_argument("--serve", action="store_true", help="start REST/WebSocket API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args()


async def amain(args: argparse.Namespace) -> int:
    preset = PRESETS[args.preset]
    util = args.util_model or preset["util"]
    cfg = AppConfig(
        backend=args.backend, main_model=args.model or preset["main"],
        util_model=None if util == "same" else util, draft_model=args.draft_model, max_kv_size=args.max_kv,
        endpoints=[u.strip() for u in args.endpoints.split(",") if u.strip()], api_key=args.api_key,
        db_path=args.db, tts=not args.no_tts, tts_backend=args.tts_backend, audio_out=args.audio_out,
        realtime_pacing=not args.no_pacing, embed_model=args.embed_model, embed_device=args.embed_device,
        show_thinking=args.show_thinking, judge_every_rounds=args.judge_every, wiki=not args.no_wiki,
        serve=args.serve, host=args.host, port=args.port)
    profiles = default_profiles()
    for k, name, voice in (("A", args.name_a, args.voice_a), ("B", args.name_b, args.voice_b)):
        if name:
            profiles[k].name = name
        if voice:
            profiles[k].voice = voice
        if args.words:
            profiles[k].max_words, profiles[k].min_words = args.words, max(20, args.words // 2)
        if args.no_think:
            profiles[k].sampling.think = False

    orch = Orchestrator(cfg, profiles)
    loop = asyncio.get_running_loop()
    print_task = asyncio.create_task(printer(orch.bus, cfg))
    try:
        await orch.start()
    except LLMError as e:
        print(f"\n{e}\n(MLX: check the model id / free memory; HTTP: start the server first, see scripts/)", file=sys.stderr)
        return 2

    # One stdin reader for the whole run: until a session exists, the first line typed is the topic; after
    # that, lines are commands. With --serve the topic may also come from the web UI (whichever is first).
    topic_future: asyncio.Future = loop.create_future()

    def route(line: str) -> None:
        if not topic_future.done():
            if line.strip():
                topic_future.set_result(("topic", line.strip()))
        else:
            orch.submit(line)

    server_task = None
    if cfg.serve:
        from debate.server import serve
        orch.topic_future = topic_future
        server_task = asyncio.create_task(serve(orch, cfg.host, cfg.port))
        await asyncio.sleep(0.3)        # let the "Web UI on ..." line print before the prompt
    start_stdin_reader(loop, route)
    install_sigint(loop, orch.submit, orch.bus)

    topic, resume = args.topic, args.resume
    if topic or resume:
        topic_future.set_result(("given", ""))
    else:
        print("\nEnter a debate topic" + (" (here or in the web UI)" if cfg.serve else "") + ": ", end="", flush=True)
        kind, value = await topic_future
        if kind == "load":
            resume = value
        else:
            topic = value
        print(f"\ntopic: {topic}" if topic else f"\nresuming {resume}")
    await orch.open_session(topic=topic, resume=resume)
    try:
        await orch.run()
    finally:
        await orch.shutdown()
        for t in (server_task, print_task):
            if t:
                t.cancel()
        print(f"\nSession saved: {orch.sid}  (resume with --resume {orch.sid})")
    return 0


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(asyncio.run(amain(args)))


if __name__ == "__main__":
    main()
