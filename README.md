# Yapinator

Two AI debaters argue a motion **forever**, in the spirit of [The Infinite Conversation](https://jamez.it/project/the-infinite-conversation/). Everything runs locally on Mac through **MLX**, with no cloud LLM and no API keys.
You can interrupt at any point to ask a debater a question, steer the moderator, or change the LLM's settings while it runs.
The debate starts and never ends on its own. Phases rotate through *opening → clash → cross-examination → steelman → crystallize*, and the Chair moves to the next sub-question when the debate on the current one is exhausted.

---

## Installation

```bash
uv venv               
source .venv/bin/activate
uv pip install -r requirements.txt


deactivate            
rm -rf .venv
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
./scripts/setup_mac.sh

python main.py --preset fast --topic "would you go back in time and kill hitler??"   (see [presets](#model-presets-and-performance))       
```


### Common ways to start

```bash
# Terminal only; you'll be asked for a topic
python main.py

# Give the topic directly
python main.py --topic "This House would ban private cars from city centres"

# Web Chamber + terminal; type the topic in the browser or the terminal
python main.py --serve
#  → open http://127.0.0.1:8765/

# Lower latency / smaller Macs
python main.py --preset fast --serve

# Text only (no audio), fastest generation
python main.py --no-tts --serve

# Fully offline (no Wikipedia lookups)
python main.py --no-wiki

# Resume a saved debate (ids are listed by /sessions or in the web Sessions tab)
python main.py --resume 20261113-185156-74ee7d --serve

# Custom debaters
python main.py --name-a Ada --voice-a af_bella --name-b Basil --voice-b bm_lewis --words 120

# Archive every spoken sentence as WAV
python main.py --audio-out ./audio

# Speculative decoding with a small draft model (faster decoding on 8B presets)
python main.py --draft-model mlx-community/Qwen3-0.6B-4bit

# Make the web UI reachable from other devices on your network (anyone on it can control the debate)
python main.py --serve --host 0.0.0.0
```

### Stopping

- **Ctrl+C** pauses (a barge-in), and a second Ctrl+C quits. Or type `/stop`.
- Everything is saved continuously to `debates.sqlite`, so any session can be resumed later.

---

## The web Chamber


### Menu bar

| Tab | What it shows / does |
|---|---|
| **Memory** | The L0–L3 tiers. The argument ledger per debater (claims, rebuttals, concessions, open questions by status). Overused examples, spent arguments, private strategy notes, unanswered challenges. A **recall tester** (search memory as either debater), episodic summaries, a filterable list of every record with its verbatim quote and source turn, and pipeline stats (curator, fact-checker, Wikipedia, stance, planner). |
| **Parameters** | Per debater, plus the memory/utility model and the judge: temperature, top-p, top-k, min-p, presence and repetition penalties, max tokens, reasoning on/off, think budget, DRY multiplier/base/length, and seed. **Focused / Balanced / Creative** presets. Name, Kokoro voice, speaking rate, max words, persona. Switches for TTS, the turn planner and terminal reasoning, and the Chair's voice. Changes apply from the next turn. |
| **Agenda** | The motion and its definitions, the current sub-question and phase, upcoming questions. Add a question, jump to the next one, swap sides, open a new motion. |
| **Fact-checks** | A live feed of Wikipedia-backed corrections, the Chair's private nudges (repetition, parroting, drift, side switches), and memory consolidations. |
| **Stats** | Charts of time to first sentence, words and reasoning per turn for each debater; a stance track; freshness (how little each debater repeats itself). |
| **Transcript** | The full searchable transcript, loading older history from the server, export to Markdown. |
| **Judge** | Call the judge. Verdict scorecards (responsiveness, reasoning, honesty, novelty, delivery, out of 10) with comments and the round winner. |
| **Sessions** | Every saved debate: resume any of them or open a new motion. |
| **Log** | Server messages and replies to commands, quick-command chips, and a box that runs any `/command`. |
| **Settings** | Server URL, reading speed, bubble linger, bubble text size, sentence badges, motion effects. |


---

## Terminal commands

Anything typed **without** a leading `/` is a moderator note to both debaters. Ctrl+C pauses.

| Command | Effect |
|---|---|
| `/ask <A\|B\|name> <question>` | Audience question to one debater, answered next (barge-in) |
| `/mod <text>` | Moderator instruction to both debaters |
| `/pause` · `/play` · `/stop` | Pause / resume / quit |
| `/set [A\|B\|both\|curator\|judge] <param> <value>` | Change an LLM parameter while it runs (see below) |
| `/params` | Show all current parameters |
| `/tts on\|off` | Text-to-speech |
| `/think on\|off` | Print reasoning and turn plans in the terminal |
| `/plan on\|off` | Plan-then-speak planner (anti-repetition), on by default |
| `/voice <A\|B\|mod> <voice>` | Kokoro voice, e.g. `af_heart af_bella af_nicole af_sky am_michael am_fenrir am_puck bf_emma bf_isabella bm_george bm_lewis bm_daniel` |
| `/speed <A\|B> <0.5–2.0>` | Speaking rate |
| `/words <A\|B> <n>` | Maximum words per turn |
| `/name <A\|B> <name>` · `/persona <A\|B> <text>` | Rename / change persona |
| `/next` | Move to the next sub-question |
| `/agenda [add <question>]` | Show the agenda / add a sub-question |
| `/swap` | The debaters switch sides |
| `/judge` | Adjudicate the recent rounds |
| `/memory [A\|B]` | Memory, fact-check, Wikipedia, stance and curator stats; a debater's private notes and open challenges |
| `/recall [A\|B] <query>` | Test memory retrieval |
| `/summary` | Verified summary of the debate so far |
| `/status` | Session, phase, question, both debaters' settings, TTS backlog, and the MLX engine's live statistics (speeds, time to first token, cached prompt tokens) |
| `/export [file.md]` | Export the transcript |
| `/sessions` · `/load <id>` · `/topic <new topic>` | Manage sessions |
| `/help` | All commands |

**Parameters for `/set`** (aliases in brackets): `temp` (t), `top_p` (topp, p), `top_k` (topk, k), `min_p` (minp), `presence` (pp), `rep` (rp), `max_tokens` (max, tokens), `think` (cot, reasoning: `on`/`off`), `budget` (reasoning tokens before the answer is forced), `dry`, `dry_len`, `seed`.

```text
/set both temp 0.9
/set B top_k 40
/set A think off          # no chain of thought for Ada (faster, shallower)
/set both budget 384      # shorter reasoning → lower latency
/set curator temp 0.1
```

---

## Architecture

```
            ┌──────────────── terminal (print UI) ───────────────┐
 you ──────▶│  stdin commands      ◀── EventBus ──▶  web Chamber  │◀── browser (WebSocket)
            └────────────────────────────┬───────────────────────┘
                                         ▼
                                  Orchestrator ── Moderator (agenda, phases, monitor, stance, judge)
                                   │      │
              Planner ◀────────────┘      └──▶ Agent A / Agent B ──▶ grounding ──▶ TTS (Kokoro subprocess)
                 │                                 │                                   │
                 ▼                                 ▼                                   ▼
          MLX engine (single GPU worker, priority queue, preemption, per-slot KV prefix cache, draft model)
                 ▲                                 ▲
   Curator (L1/L2 memory)   Fact-checker ◀── Wikipedia (knowledge.py)   NLI cross-encoder (CPU)
                 │
          Memory system: L0 working · L1 episodic · L2 semantic · private notes · L3 SQLite/FTS5/vectors
```

---

## Files and data

```
infinite-debate-mac/
├── main.py                 # entry point (CLI flags above)
├── requirements.txt
├── scripts/
│   ├── setup_mac.sh        # one-time setup + model pre-download
│   └── serve_vllm_metal.sh # optional OpenAI-compatible server (--backend http)
├── web/index.html          # the Chamber (served at /)
├── client-ts/              # TypeScript SDK + CLI
└── debate/
    ├── mlx_engine.py       # in-process MLX engine: scheduler, KV prefix cache, samplers, think budget
    ├── llm.py              # HTTP backend (OpenAI-compatible)
    ├── orchestrator.py     # turn loop, barge-in, commands, background jobs
    ├── agent.py            # debater: prompt assembly, streaming, sentence filters
    ├── planner.py          # plan-then-speak, novelty / side / overused-example gates
    ├── moderator.py        # resolution, agenda, phases, stance checks, judge
    ├── monitor.py          # recycling / parroting / drift detection
    ├── grounding.py        # citations, quotes, sanitising, speakable text
    ├── factcheck.py        # claim extraction + Wikipedia verification
    ├── knowledge.py        # Wikipedia client, fact sheet, date repair
    ├── stance_nli.py       # NLI cross-encoder (CPU)
    ├── prompts.py          # all system prompts
    ├── tts.py, tts_worker.py  # Kokoro in a subprocess, playback, audio events
    ├── server.py           # FastAPI REST + WebSocket
    ├── cli.py, events.py, config.py
    └── memory/             # store (SQLite/FTS5), embed, working, system, curator
```

- **Database:** `debates.sqlite` (or `--db`) holds sessions, turns, memory records, summaries and vectors.
- **Models:** the Hugging Face cache (`~/.cache/huggingface`).
- **Audio:** only saved when `--audio-out DIR` is given.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Web UI says **offline** / "no live link" and stays on "This House awaits a motion" | Use the latest `debate/server.py` and `pip install -r requirements.txt` (it needs `websockets`). Restart with `--serve` and hard-refresh the page. |
| `use a native arm64 Python` | You're on an x86 (Rosetta) Python. Install an arm64 Python (python.org or `brew install python@3.12`) and recreate `.venv`. |
| Out of memory / swapping | Use a smaller `--preset`, `--util-model same`, `--max-kv 8192`, and close other GPU-heavy apps. |
| Slow first sentence | `--preset fast`, `/set both budget 384`, `--draft-model …`. Check `/status`. |
| No sound | `brew install portaudio`, check the macOS output device, `/tts on`. In the browser, click **Listen** (browsers need one click before audio can play). |
| Odd pronunciation / espeak errors | `brew install espeak-ng` |
| Wikipedia errors / offline | It recovers on its own (circuit breaker, 2-minute cooldown). Or run `--no-wiki`. |
| "memory is lagging" | Normal in the first turns. If it persists, use a lighter util model or a smaller preset. |
| Want to run the debate on another machine and watch on the Mac | Start that machine with `--serve --host 0.0.0.0` and open `web/index.html?server=http://<host>:8765`. |

---

## Demo

https://github.com/user-attachments/assets/b53775a4-f8f1-42a3-a126-34dc80a350b4

---

## Research behind it

- **The Infinite Conversation** (jamez.it): the endless, radio-like format.
- **Multi-agent debate**, *Improving Factuality and Reasoning through Multiagent Debate* (arXiv 2305.19118).
- **Bounded history and anti-collusion** in long agent conversations (arXiv 2609.24967): the bounded verbatim window and condensed history.
- **s1: simple test-time scaling** (arXiv 2501.19393): thinking-budget forcing.
- **SAFE / FActScore**: atomic claim extraction and retrieval-grounded verification. FEVER-style NLI gating.
- **Generative agents / MemGPT-style tiered memory**: working, episodic and semantic tiers, reflection, retention-weighted retrieval.
- **DRY sampler** (text-generation-webui / llama.cpp): sequence-repetition penalty.
- **Kokoro-82M** (hexgrad): TTS. **MLX / mlx-lm / mlx-audio** (Apple): inference.
- **Run on Kaggle**: [link](https://www.kaggle.com/code/nihilisticneuralnet/yapening-kaggle)
