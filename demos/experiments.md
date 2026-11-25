# Features and capabilities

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


---

# Design history: what was tried, what broke, and how it was fixed

This project was built by running long debates, reading the logs (`/memory` output included), and fixing what went wrong. This section records the main design decisions and the failures that shaped them, so the reasons behind the code aren't lost.

## Why the main components exist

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
