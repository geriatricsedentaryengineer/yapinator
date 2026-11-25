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

---

## Design history: what was tried, what broke, and how it was fixed

This project was built by running long debates, reading the logs (`/memory` output included), and fixing what went wrong. This section records the main design decisions and the failures that shaped them, so the reasons behind the code aren't lost.

### Why the main components exist

#### Why Wikipedia for fact grounding
- **The problem:** small local models (4–8B) confidently invented historical facts. Logs showed "the 1938 Reichstag fire" (it was 1933), wrong treaty years, and organisations that never existed. The model's own knowledge was the source of the problem, so it could not be the fix.
- **Options considered:**
  - **A web search API:** needs keys and quotas, and returns noisy, SEO-heavy pages.
  - **A local knowledge base:** limited coverage, and big to ship.
  - **Wikipedia:** free, no key, very broad coverage of the named events, people and organisations debaters cite, a fast REST summary endpoint, and citable.
- **How it is used, three ways, cheapest first:**
  1. **Prevention:** a *fact sheet* of real summaries goes into the debaters' prompts at session start.
  2. **Deterministic repair:** wrong years attached to known events are corrected before the sentence is spoken. This uses no LLM, so it is instant and can't hallucinate.
  3. **Verification after the turn**, in the style of SAFE / FActScore: extract atomic claims, search, and judge each claim against the retrieved text only.
- **Everything runs on CPU and network threads, never the GPU.** `--no-wiki` turns it off for offline use.

#### Why an NLI cross-encoder (`nli-deberta-v3-xsmall`)
- **The problem:** the same small LLM was being asked to grade things, and it was unreliable at it.
  - **Fact-checks:** it marked true claims as "contradicted".
  - **Side checks** ("is Basil still arguing his side?"):
    - it gave one-word abstract answers;
    - it showed **position bias**, favouring whichever option was listed first;
    - a "summarise the conclusion" step just parroted the resolution back;
    - an LLM grading its own family's output isn't an independent check.
- **Why NLI:** a natural-language-inference cross-encoder is trained for exactly this question: does text A entail or contradict text B?
  - It is small (about 70M parameters) and runs on the CPU, leaving the GPU free.
  - It is deterministic, takes milliseconds, and is independent of the debater model.
- **Where it is used:**
  - **Fact-checker gate (FEVER-style):** "contradicted" needs NLI contradiction against the Wikipedia text, as well as the LLM verdict.
  - **Stance tie-break and veto:** used when the two orderings of the forced-choice question disagree, or when both claim a debater switched sides.
  - **Planner:** a side check on each planned move.
- **Lesson learned:** run NLI on **sentences**, not whole paragraphs. On a paragraph the signal was diluted and the results were noise.

#### Why tiered memory, with exact quotes
- **The problem:** an 8B model's context can't hold a debate that never ends, and plain recursive summaries **hallucinate**: they invent concessions, swap who said what, and blur positions.
- **Fix:**
  - L0 keeps the last turns word for word.
  - L1 summaries must cite turns, and uncited sentences are dropped.
  - Every L2 argument record stores the speaker's **exact words** and source turn: a quote is repaired to the exact span or the record is rejected.
  - Retrieval is hybrid (BM25 + dense, RRF), weighted by recency and retention, and **abstains** when nothing is relevant rather than returning something loosely related.
  - SQLite (WAL + FTS5) makes everything persistent and resumable, with no server to run.

#### Why a turn planner (plan-then-speak)
- **The problem:** even with nudges, debaters kept making the same three arguments with fresh wording.
- **Fix:** a short planning call before each turn picks **one new move**:
  - its type rotates among the least-used kinds (counterexample, mechanism, stakeholder, thought experiment, burden of proof…);
  - it is rejected if it is too similar to a spent argument (embedding similarity ≥ 0.84), argues the wrong side, or relies on an overused example.
- Repetition is prevented before generation instead of being filtered out afterwards.

#### Why Kokoro runs in its own process
- **The problem:** running TTS inside the LLM process made the two compete for Metal and the Python GIL. Speech stuttered and decoding slowed.
- **Fix:** Kokoro (mlx-audio) runs in a spawned subprocess that talks over queues. The embedder also stays on the CPU, so the GPU belongs to the LLM.

### Problems found in debate logs, and their fixes

#### Moderator & dialogue
| Symptom (from logs) | Root cause | Fix |
|---|---|---|
| The moderator declared "convergence" or "repetition" and switched topics after a single exchange | An embedding-similarity convergence detector: two turns *on the same topic* look similar even when they disagree. A stagnation counter then pivoted too fast. | Replaced by `DialogueMonitor`: it measures lexical recycling, parroting of the opponent, restated arguments and drift. Nudges are private, windowed and have cooldowns. An early pivot needs at least 4 rounds **and** a nudge that already failed. |
| A topic typed as a question ("Should we…?") confused everything downstream | The resolution wasn't declarative, so "PRO" and "CON" had no clear meaning | The motion is validated as a declarative resolution with opposite anchors, and re-framed with a retry if not |
| A debater framed a persecuted group as partly responsible for its own persecution | No explicit guardrail in the debater or planner prompts | A hard rule in the debater prompt (rule 7) and a ban in the planner. Kept in every mode, including comedy. |
| Basil was told he'd "argued Ada's thesis" when he hadn't (T44) | The forced-choice LLM check was fooled by a turn that *echoed* the other side's words before rejecting them | The question is asked twice with the options swapped (removes position bias). A unanimous "switched sides" verdict is **vetoed** unless NLI on the whole turn agrees. |

#### Repetition
| Symptom | Root cause | Fix |
|---|---|---|
| The same arguments again and again | No memory of which arguments had been used | Arguments grouped into families; a *spent* ledger (argued in 2 or more turns) is shown to the speaker; the planner's novelty gate |
| The same sentences and pet phrases | Sampling alone doesn't prevent phrase reuse | Near-duplicate sentences dropped (fuzzy ≥ 90), overused 5-word phrases filtered, DRY sampler |
| Steelman turns came out empty | Steelmanning *means* restating the opponent, and the filters removed exactly that | In the steelman phase, only the speaker's own earlier sentences count as repeats |
| About 50 turns all circled "expose the Reichstag fire → prevent the 1938 Anschluss" | Arguments counted as "new" while running through the same scenario | An **overused-example ledger**: names or years in at least 5 of the last 8 turns, used by both sides, are retired. The planner rejects moves that rely on them. |

#### Generation (MLX engine)
| Symptom | Root cause | Fix |
|---|---|---|
| Empty or cut-off answers after long reasoning | Qwen3's thinking used up `max_tokens` before the answer started | **Thinking-budget forcing** (s1): at the budget, `</think>` is injected into the *same* KV cache and generation continues straight into the answer, with no re-prefill. The default budget was later cut from 640 to 512 tokens because time to first sentence had grown to 10–12 s. |
| Chinese characters in English turns; words cut mid-way | The DRY repetition penalty pushed probability onto CJK tokens and word fragments | A CJK token ban, gentler DRY settings, DRY applied only to **word-start** tokens, and the presence penalty counted over generated tokens only |
| Memory extraction and summaries never ran | One GPU, and debater turns always came first | A priority queue (debater > interactive > extraction / fact-check > summaries > idle), cooperative preemption, and dropping background jobs that are no longer needed |
| Debaters spoke from stale memory ("memory is lagging") | Background jobs fell several turns behind | **Bounded memory lag:** before speaking, a debater waits (at most 30 s) until memory is no more than 2 turns behind. The warning is suppressed during warm-up. |
| Planning notes read out loud; "Ada argues…" in Ada's own voice | The model leaked plan text and talked about itself in the third person | A plan-leak sentence filter, and conversion to the first person |

#### Grounding & fact-checking
| Symptom | Root cause | Fix |
|---|---|---|
| A flood of "fact-check: unverified quote" | Exact-match quote checking flagged honest paraphrases and scare quotes | Each quote is classified (real quote, scare quote, paraphrase), aligned to the exact span (fuzzy ≥ 70, never across clause boundaries), and checked for misattribution. Scare quotes are removed. |
| Memory starved: more points rejected than extracted (54 vs 42) | The curator's paraphrased quotes didn't match the transcript closely enough | Quote repair to the best exact sentence, a semantic fallback (embedding similarity ≥ 0.8; the stored quote is still real words), and citations added automatically when obvious |
| True claims marked "contradicted" | The small verifier misread the retrieved text | A "contradicted" verdict now needs all of: a relevant article, a correction whose details really appear in the article and differ from the claim, and **NLI contradiction** |
| A claim about one year got the verdict for a different year | The verdict cache matched on fuzzy text only | The cache key needs the **same set of numbers** plus fuzzy match ≥ 90 |
| The real 1938 Anschluss flagged "no record found"; predictions and questions flagged too | The best-matching article didn't mention the name, and counterfactuals ("would have averted…") were treated as factual claims | Claims with *would / might / could / if* or a question mark are skipped, keeping only the facts they presuppose. Before saying "no record", **each named entity is searched for on its own**. |
| "Hitler's 1919 …" escaped the date check | The possessive broke entity matching | Possessives stripped; coreference ("the fire" → Reichstag fire) handled |
| A "⁽ᵘⁿᵛᵉʳⁱᶠⁱᵉᵈ⁾" mark on almost every sentence | Any year counted as an "empirical claim", and history debates are full of years | The mark is now for statistics and "studies show" claims only. Dates are handled by the Wikipedia checks. |
| Wikipedia switched off for the rest of the session | Three transient errors disabled it permanently | A circuit breaker with a 2-minute cooldown, retries on 429 / 5xx / timeouts |
| The fact sheet timed out at session start | Lookups ran one at a time | Concurrent lookups (at most 4), merged duplicate requests, a 45 s limit with partial results |

#### Web UI & demo
| Symptom | Root cause | Fix |
|---|---|---|
| The page loaded but said **offline** and never left "awaits a motion" | `server.py` used `from __future__ import annotations` with `WebSocket` imported *inside* a function. FastAPI couldn't resolve the annotation, so every WebSocket was closed and every POST returned 422. | Imports and request models moved to module level. The page now loads state over plain HTTP first and explains "no live link". `websockets` is pinned in the requirements. |
| Speech bubbles overlapped; the moderator's text showed through Basil's bubble | Every bubble stayed visible and semi-transparent | One bubble at a time: the current speaker's appears when their speech starts and fades out about 1 s after it ends (adjustable). Bubbles are solid, and the timing footer appears only after the turn has been spoken. |
| The demo MP4 had **no voices** | Audio reached the recorder through the event bus, which drops events for slow listeners, and the WAV header was only written on a clean exit | A **direct tap** in the TTS player thread; raw PCM written to disk as it plays; time limits on every shutdown step; unfinished recordings **recovered** automatically on the next run |

#### Kaggle / CUDA edition (shared history)
- **vLLM refused `--disable-log-requests`:** the flag was removed in newer vLLM, so it was dropped from the launch script.
- **`!uv venv` in notebooks used the wrong interpreter:** fixed with `{sys.executable}`.
- **The UI isn't reachable from a Kaggle kernel:** a Cloudflare quick-tunnel cell was added.

### Non-bugs worth knowing
- **Words run together in pasted logs** ("theircontrol"): an artifact of copying wrapped terminal text. `/export` gives the exact transcript.
- **"memory is lagging" in the first few turns** is expected. The fact sheet and model warm-up overlap the first exchanges.
- **Qwen3 sometimes tones down `--spicy` humour.** That's the model's own tuning, not a bug; a higher temperature helps.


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
