# Infinite Debate — Apple silicon edition

Two AI debaters argue a motion **forever**, in the spirit of [The Infinite Conversation](https://jamez.it/project/the-infinite-conversation/). A moderator chairs the debate, a tiered memory keeps every argument traceable to the transcript, Wikipedia keeps the facts honest, and Kokoro gives each speaker a voice. Everything runs locally on your Mac's GPU through **MLX**, with no cloud LLM and no API keys.

You can watch in the terminal or in the **web Chamber**, a browser view of an Oxford Union-style debating chamber with talking avatars. You can interrupt at any point to ask a debater a question, steer the moderator, or change the LLM's settings while it runs.

```
┌──────────── The Chamber (http://127.0.0.1:8765) ────────────┐
│                  [ Moderator · blue ]                       │
│   [ Ada · green ]       ⟨ despatch box ⟩     [ Basil · red ] │
│     Proposition          AYES 2 · NOES 1        Opposition   │
│                 audience · amber questioner                 │
└──────────────────────────────────────────────────────────────┘
```

---

## Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Running](#running)
4. [The web Chamber](#the-web-chamber)
5. [Terminal commands](#terminal-commands)
6. [Command-line options](#command-line-options)
7. [Features and capabilities](#features-and-capabilities)
8. [Architecture](#architecture)
9. [Model presets and performance](#model-presets-and-performance)
10. [APIs: REST, WebSocket, TypeScript client](#apis-rest-websocket-typescript-client)
11. [Files and data](#files-and-data)
12. [Troubleshooting](#troubleshooting)
13. [Research behind it](#research-behind-it)

---

## Requirements

| | |
|---|---|
| **Mac** | Apple silicon (M1–M5). Tuned for an M5 Pro. |
| **macOS** | 14 (Sonoma) or newer |
| **Memory** | 16 GB minimum (with the `fast` or `tiny` preset), 24 GB+ recommended (`balanced`), 32 GB+ for `quality` |
| **Disk** | about 6–12 GB for models, depending on the preset |
| **Python** | 3.10–3.12, **native arm64**, not Rosetta (`python3 -c "import platform; print(platform.machine())"` must print `arm64`) |
| **Homebrew** | for `espeak-ng` (Kokoro's pronunciation fallback) and `portaudio` (speaker output) |
| **Internet** | for the first model download, and for Wikipedia fact grounding while debating. Use `--no-wiki` to run fully offline after setup. |

---

## Installation

```
uv venv               
source .venv/bin/activate
uv pip install -r requirements.txt


deactivate            
rm -rf .venv
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
./scripts/setup_mac.sh

python main.py --preset fast --topic "would you go back in time and kill hitler??"          
```

### One-step setup (recommended)

```bash
unzip infinite-debate-mac.zip && cd infinite-debate-mac
chmod +x scripts/*.sh
./scripts/setup_mac.sh                 # balanced preset (Qwen3-8B-4bit + Qwen3-4B-4bit)
# PRESET=fast ./scripts/setup_mac.sh   # 16 GB Macs: Qwen3-4B + Qwen3-1.7B
```

The script:
1. checks for macOS on arm64 and Homebrew;
2. runs `brew install espeak-ng portaudio` if they're missing;
3. creates `.venv` and installs `requirements.txt`;
4. pre-downloads the preset's two LLMs, Kokoro-82M (MLX), the `bge-small` embedder and the NLI stance model;
5. prints the MLX version and device, to confirm Metal is in use.

### Manual setup

```bash
brew install espeak-ng portaudio
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# models download automatically on first run (slower first start)
```

### Optional extras

- **PyTorch TTS backend** (`--tts-backend torch`): `pip install kokoro>=0.9.4 torch`
- **TypeScript client**: Node 18+, then `cd client-ts && npm install`
- **vllm-metal server** (only needed when many clients share one Mac): `./scripts/serve_vllm_metal.sh`

---

## Running

Always activate the environment first:

```bash
source .venv/bin/activate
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

### What a first run looks like

1. The models load: the debater model, the utility model, the embedder, Kokoro in its own process, and the NLI model.
2. You give a motion, in the terminal or the browser.
3. The **Chair** turns it into a declarative resolution with definitions, assigns sides (Ada = Proposition, Basil = Opposition by default), and builds an agenda of sub-questions.
4. A **Wikipedia fact sheet** for the real events and people involved is loaded into the debaters' reference facts.
5. The debate starts and never ends on its own. Phases rotate through *opening → clash → cross-examination → steelman → crystallize*, and the Chair moves to the next sub-question when the debate on the current one is exhausted.

---

## The web Chamber

Start with `--serve` and open **http://127.0.0.1:8765/**. It's a single file (`web/index.html`) with no build step and no outside assets. The terminal keeps working at the same time.

### The stage

- **Avatars:** **Ada** in green on the Proposition bench, **Basil** in red on the Opposition bench, the **Moderator** in blue in the Chair (bow tie, glasses, wig), and the audience below, where an **amber** questioner speaks your questions. Avatars blink, nod while speaking, and a spotlight follows whoever has the floor.
- **Moving mouths:**
  - **Listen** on: Kokoro's audio streams to the browser and mouths follow the voice's real loudness (WebAudio analyser).
  - **TTS** on, Listen off: mouths and text follow the server's speech timing.
  - **TTS** off: text is typed at an adjustable reading speed and mouths move while it types.
- **Speech bubbles:** only the current speaker's bubble is shown. It appears when their speech starts and fades out about a second after it ends (adjustable under *Settings → bubble linger*). Bubbles show the live text plus badges:
  - *date fixed*, *quote fixed*: deterministic repairs;
  - *bad cite*, *quote?*, *misattributed*: grounding failures;
  - *unverified*: statistics with no source;
  - in the footer, once the turn is spoken: time to first sentence, word count, reasoning length, a fact-check flag, and whether the debater stayed on their own side.
- **"Thinking" dots** show in a debater's bubble while they reason and nobody else is speaking. **Reasoning** (`R`) shows their chain of thought and turn plan as a thought cloud.
- **The Division**, on the despatch box, counts judge verdicts as Ayes (Proposition) and Noes (Opposition).
- **Banners** announce phase changes, and pausing dims the House.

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

### Dock and shortcuts

The bottom bar has **Pause/Resume**, **Next question**, **Judge**, **Swap**, **TTS**, **Listen**, **Reasoning** and **Fullscreen**. The input box sends:

- a **Moderator note** to both debaters,
- **Ask Ada / Ask Basil**: an audience question that the debater answers next, interrupting whatever was queued,
- any **`/command`**.

| Key | Action |
|---|---|
| `Space` | pause / resume |
| `/` | focus the input |
| `M` / `P` | open Memory / Parameters |
| `L` | toggle Listen (browser audio) |
| `R` | toggle reasoning thought clouds |
| `Esc` | close panels |

To open the page from another machine, use `index.html?server=http://<mac-ip>:8765` (start the server with `--host 0.0.0.0`), or set the server URL under Settings.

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

## Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--topic TEXT` | asked for | Debate motion |
| `--resume ID` | — | Resume a saved session |
| `--preset` | `balanced` | `quality` · `balanced` · `fast` · `tiny` (see [presets](#model-presets-and-performance)) |
| `--backend` | `mlx` | `mlx` (in-process) or `http` (any OpenAI-compatible server) |
| `--model REPO` | from preset | Override the debater model (MLX repo id) |
| `--util-model REPO` | from preset | Override the memory/moderator model; `same` reuses the main model (saves memory) |
| `--draft-model REPO` | — | Speculative-decoding draft, e.g. `mlx-community/Qwen3-0.6B-4bit` |
| `--max-kv N` | — | Cap KV-cache tokens per slot (low-memory Macs) |
| `--endpoints URL` | `http://localhost:8000/v1` | For `--backend http` |
| `--api-key` | `EMPTY` | For `--backend http` |
| `--db PATH` | `debates.sqlite` | Session database |
| `--no-tts` | off | Disable text-to-speech |
| `--tts-backend` | `mlx` | `mlx` (mlx-audio, Metal, separate process) or `torch` (PyTorch MPS) |
| `--audio-out DIR` | — | Save every spoken sentence as WAV |
| `--no-pacing` | off | Don't pace turns to audio length (headless) |
| `--embed-model` | `BAAI/bge-small-en-v1.5` | Memory embedder |
| `--embed-device` | `cpu` | Keeps the GPU free for the LLM |
| `--show-thinking` | off | Print reasoning in the terminal |
| `--no-wiki` | off | Offline: no Wikipedia grounding |
| `--no-think` | off | Disable chain of thought for both debaters |
| `--judge-every N` | `0` | Auto-judge every N rounds (0 = only `/judge`) |
| `--name-a/--name-b` | Ada / Basil | Debater names |
| `--voice-a/--voice-b` | `af_heart` / `bm_george` | Kokoro voices |
| `--words N` | per profile | Max words per turn for both |
| `--serve` | off | Start the web Chamber + REST/WebSocket API |
| `--host` / `--port` | `127.0.0.1` / `8765` | Server address |
| `-v, --verbose` | off | Debug logging |

---

## Features and capabilities

### The debaters
- **Two Qwen3 reasoning models** (thinking mode) with detailed system prompts covering:
  - a fixed side and thesis anchor, first-person identity, and a persona;
  - rules for quoting the opponent exactly, citing turns `[T12]` and memory `[M34]`;
  - a reference-facts section from Wikipedia, and never inventing dates, names or statistics;
  - handling hypothetical premises honestly, and guardrails such as not blaming victims.
- **Plan-then-speak.** Before each turn a short planning call picks *one* new move. Its type rotates among the least-recently-used kinds: historical case, counterexample, thought experiment, stakeholder, mechanism, definition, limits of an analogy, second-order effect, burden of proof, and so on. It is rejected if it repeats an argument already made, argues the wrong side, or rests on an **overused example**.
- **Thinking-budget forcing** (s1). Reasoning is capped at a token budget, and then `</think>` is injected into the same KV cache so the answer always gets made.
- **Streaming speech.** Sentences are spoken as they are generated, and the next turn is prepared while the current one plays, like a radio broadcast.

### The moderator (the Chair)
- Turns any topic into a **declarative resolution** with definitions and opposing anchors, checked and retried if malformed.
- Keeps an **agenda** of sub-questions, replenished automatically.
- Runs **phases**: opening, clash, cross-examination, steelman, crystallize.
- **Dialogue monitor:** detects recycled phrasing, parroting of the opponent, restated arguments and topic drift. It sends windowed private nudges with cooldowns, and moves to the next question only after enough rounds and a nudge that didn't work.
- **Side-drift detection:**
  - an order-swapped forced-choice LLM check (removes position bias),
  - an NLI cross-encoder (`nli-deberta-v3-xsmall`, CPU) breaks ties and vetoes false alarms,
  - so a debater who starts arguing the other side is quietly corrected.
- An optional **judge** scores responsiveness, reasoning, honesty, novelty and delivery.

### Tiered, cognitively-inspired memory
Hot context is kept separate from persistent storage, and every record links back to the exact words in the transcript, so memory cannot hallucinate.

| Tier | Holds | Notes |
|---|---|---|
| **L0 working** | The last few turns, verbatim | Bounded window; older turns become condensed points |
| **L1 episodic** | Recursive summaries with turn citations | Uncited sentences are dropped; citations are added automatically when obvious |
| **L2 semantic** | Argument graph: claims, evidence, rebuttals, concessions, questions, each with a status (open, contested, conceded, answered, lapsed) | Each record stores the speaker's **exact quote**, repaired to an exact span or rejected |
| **Private** | Each debater's strategy notes | Never shown to the opponent |
| **L3 store** | SQLite (WAL) + FTS5 + `bge-small` vectors | Survives restarts; any session resumes |

**Retrieval:**
- hybrid BM25 + dense search merged with reciprocal-rank fusion;
- re-scored by recency, importance and an Ebbinghaus-style retention curve;
- MMR keeps results diverse, and retrieval **abstains** when nothing is relevant.

**Anti-repetition memory:**
- arguments are clustered into families, and an argument used in two or more turns goes on a *spent* list;
- examples used in most recent turns by both sides are *retired*;
- challenges that go unanswered for too long *lapse*.

### Fact grounding (Wikipedia)
- **Fact sheet.** At session start, summaries of the real events and people the motion invokes go into the debaters' prompts.
- **Deterministic date repair** ("the 1938 Reichstag fire" becomes 1933, before it is spoken), including possessives and coreference.
- **Claim verification** in the style of SAFE / FActScore:
  1. atomic claims are extracted (including facts presupposed inside hypotheticals; predictions and questions are skipped);
  2. each claim is searched on Wikipedia;
  3. it is judged against the retrieved text only;
  4. a "contradicted" verdict also needs an NLI contradiction check.
- **"No record found"** is only flagged after the named entity itself has been searched for.
- A circuit breaker, concurrency limits, retries, and a year-exact verdict cache. Lookups run on the CPU and network, never the GPU.

### Output hygiene
- Quotes are checked against the transcript, repaired to the exact words, and misattributions are flagged.
- Turn and memory citations are validated.
- Near-duplicate sentences and overused catchphrases are dropped (steelman turns may restate the opponent).
- Planning text that leaks into speech is removed, self-references are fixed, and stray CJK tokens are banned at decode time.

### Voice (Kokoro-82M)
- Kokoro runs on **mlx-audio (Metal) in a separate process**, so it never competes with the LLM thread. `--tts-backend torch` uses PyTorch MPS instead.
- Per-speaker voices and rates, a narrated moderator, and playback through CoreAudio speakers.
- Epoch-based flushing, so an interruption cuts speech immediately.
- Optional WAV archive, and audio streaming to the browser over WebSocket.

### Control and persistence
- Interrupt at any moment: audience questions (barge-in), moderator notes, pause/resume, next question, swap sides, new motion.
- Change any LLM parameter while it runs, per debater, for the memory model and for the judge.
- Sessions auto-save and resume; transcripts export to Markdown.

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

**Why MLX in-process, not vLLM?**
- CUDA vLLM does not run on macOS. The Mac serving stacks (vllm-metal, vllm-mlx) add a scheduler, paged KV and an HTTP hop, which only pays off when many clients overlap.
- A debate is one decode stream plus short background jobs. On Apple silicon a single stream is limited by memory bandwidth, so calling `mlx_lm` directly gives the lowest latency.
- `debate/mlx_engine.py` rebuilds what matters from those stacks:
  - **Priority queue:** debater 0 > interactive 1 > extraction, stance and fact-check 2 > summaries, reflection and agenda 3 > idle 4.
  - **Cooperative preemption:** a debater turn interrupts a running background job between tokens.
  - **Per-slot KV prefix caches:** the large system prompt is never prefilled twice.
  - **Stale-job dropping:** background jobs that are no longer needed are skipped.
  - **Decode-time samplers:** DRY (word-start tokens only) and a presence penalty over generated tokens.
  - **Optional speculative decoding.**
- **Bounded memory lag:** a debater waits briefly (at most 30 s) if memory falls more than 2 turns behind, so the speaker never works from stale memory.

---

## Model presets and performance

| Preset | Debaters (main) | Memory / moderator (util) | Unified memory |
|---|---|---|---|
| `quality` | Qwen3-8B-8bit | Qwen3-4B-4bit | ≥ 32 GB |
| **`balanced`** (default) | Qwen3-8B-4bit | Qwen3-4B-4bit | ≥ 24 GB |
| `fast` | Qwen3-4B-4bit | Qwen3-1.7B-4bit | ≥ 16 GB |
| `tiny` | Qwen3-1.7B-4bit | Qwen3-0.6B-4bit | 16 GB / on battery |

**Rules of thumb:**
- Decode speed is roughly memory bandwidth divided by the size of the weights, so halving the debater model roughly doubles its speed.
- With TTS on, the next turn is generated while the current one plays. You mostly feel latency on the first turn and after barge-ins.
- `/status` prints live prefill and decode speeds, time to first token, and cached prompt tokens.

**Ways to reduce latency:**
- `--preset fast`
- `/set both budget 384`
- `--draft-model mlx-community/Qwen3-0.6B-4bit`
- `--util-model same`, on tight memory
- `--max-kv 8192`, on 16 GB Macs

---

## APIs: REST, WebSocket, TypeScript client

With `--serve`:

| Endpoint | Purpose |
|---|---|
| `GET /` | The web Chamber |
| `GET /api/state` | Snapshot: resolution, phase, question, round, debaters and their parameters, paused, TTS, `awaiting_topic` |
| `GET /api/transcript?limit=N` | Recent turns |
| `GET /api/memory` | Tiers, records, summaries, scoreboard, notes, challenges, spent arguments, overused examples, pipeline stats |
| `GET /api/params` | All sampling parameters and pipeline switches |
| `GET /api/agenda` | Resolution, definitions, current question, phase, pending questions |
| `GET /api/recall?q=…&viewer=A` | Memory retrieval as a debater |
| `GET /api/sessions` · `GET /api/export` | Saved sessions · Markdown transcript |
| `POST /api/command {"text": "/set A temp 0.9"}` | Any console command |
| `POST /api/start {"topic": "…"}` or `{"resume": "<id>"}` | Supply the first motion when started without one |
| `WS /ws` | Live events. Send `{"type":"command","text":…}`, `{"type":"start","topic":…}`, or `{"type":"subscribe","audio":true,"think":true}` |

**Event types:** `hello`, `session`, `turn_start`, `sentence` (with grounding flags), `think`, `turn_end` (latency and words), `turn_cancelled`, `speaking`, `audio` (PCM16 base64), `phase`, `agenda`, `moderation`, `factcheck`, `stance`, `health`, `memory`, `summary`, `reflection`, `judge`, `system`.

**TypeScript client** (`client-ts/`, an SDK plus a terminal client):

```bash
cd client-ts && npm install
npx tsx src/cli.ts --url ws://127.0.0.1:8765/ws [--audio-dir ./audio] [--think]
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

## Research behind it

- **The Infinite Conversation** (jamez.it): the endless, radio-like format.
- **Multi-agent debate**, *Improving Factuality and Reasoning through Multiagent Debate* (arXiv 2305.19118).
- **Bounded history and anti-collusion** in long agent conversations (arXiv 2609.24967): the bounded verbatim window and condensed history.
- **s1: simple test-time scaling** (arXiv 2501.19393): thinking-budget forcing.
- **SAFE / FActScore**: atomic claim extraction and retrieval-grounded verification. FEVER-style NLI gating.
- **Generative agents / MemGPT-style tiered memory**: working, episodic and semantic tiers, reflection, retention-weighted retrieval.
- **DRY sampler** (text-generation-webui / llama.cpp): sequence-repetition penalty.
- **Kokoro-82M** (hexgrad): TTS. **MLX / mlx-lm / mlx-audio** (Apple): inference.
- https://arxiv.org/abs/2305.19118
- https://www.kaggle.com/code/nihilisticneuralnet/yapening-kaggle
