"""Orchestrator: the infinite debate loop + command handling.

Pipelining (latency/throughput):
  - Turn N+1 is generated while turn N is still being spoken (bounded by max_audio_backlog_turns),
    so the audience never waits on the LLM after the first turn.
  - Each sentence goes to TTS as soon as it is complete and fact-checked.
  - Memory extraction / summarisation / reflection run as low-priority jobs on the MLX GPU worker,
    filling the idle time while audio plays; a debater turn preempts them between tokens.
  - User interjections preempt (barge-in) a turn that has not started playing yet; its partial output
    is discarded and the addressed agent answers next.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from . import prompts as P
from .agent import Debater
from .config import AgentProfile, AppConfig, Sampling, parse_bool
from .events import EventBus
from .grounding import Grounder, speakable
from .llm import LLMError
from .mlx_engine import make_llm
from .memory import Embedder, MemorySystem, Store, Turn
from .memory.curator import Curator
from .moderator import Moderator
from .planner import TurnPlanner
from .factcheck import FactChecker, has_specifics
from .knowledge import WikiKnowledge
from .stance_nli import StanceNLI
from .tts import TTSEngine

log = logging.getLogger("orchestrator")

HELP = """Commands (anything typed without a leading / is a Moderator note to both debaters):
  /ask <A|B|name> <question>   audience question to one debater (answered next, barge-in)
  /mod <text>                  moderator instruction to both debaters
  /pause | /play | /stop       pause (also Ctrl+C) / resume / quit
  /set [A|B|both|curator|judge] <param> <value>
                               params: temp top_p top_k min_p presence rep max_tokens think budget dry dry_len seed
  /params                      show current LLM params
  /tts on|off                  toggle text-to-speech        /think on|off  show/hide reasoning + turn plans
  /plan on|off                 plan-then-speak anti-repetition planner (default on)
  /voice <A|B|mod> <voice>     Kokoro voice (af_heart, af_bella, am_michael, am_fenrir, bm_george, bf_emma, ...)
  /speed <A|B> <0.5-2.0>       speaking rate                /words <A|B> <max>  turn length
  /name <A|B> <name>           rename                        /persona <A|B> <text>  change persona
  /next                        pivot to the next sub-question  /agenda [add <question>]
  /swap                        debaters switch sides           /judge  adjudicate recent rounds
  /memory [A|B]                memory stats / private notes    /recall [A|B] <query>  test retrieval
  /summary                     verified summary so far         /status
  /export [file.md]            export transcript               /sessions | /load <id> | /topic <new topic>
  /help"""


class Orchestrator:
    def __init__(self, cfg: AppConfig, profiles: dict[str, AgentProfile]) -> None:
        self.cfg, self.profiles = cfg, profiles
        self.bus = EventBus()
        self.store = Store(cfg.db_path)
        self.llm = make_llm(cfg)
        self.util_sampling = Sampling(temperature=0.2, top_p=0.9, top_k=20, presence_penalty=0.0,
                                      repetition_penalty=1.0, max_tokens=1200, think=False)
        self.judge_sampling = Sampling(temperature=0.2, top_p=0.9, top_k=20, presence_penalty=0.0,
                                       repetition_penalty=1.0, max_tokens=900, think=False)
        self.names: dict[str, str] = {k: p.name for k, p in profiles.items()}
        self.cmd_q: asyncio.Queue[str] = asyncio.Queue()
        self.unpaused = asyncio.Event()
        self.stopped = False
        self.sid = ""
        self.gen_task: asyncio.Task | None = None
        self.current_turn_no: int | None = None
        self._preempted = False
        self.next_turn_no = 1
        self.last_speaker: str | None = None
        self.next_override: str | None = None
        self.interjections: dict[str, Turn] = {}
        self.fact_notes: dict[str, list[str]] = {"A": [], "B": []}
        self.agent_turn_counts: dict[str, int] = {"A": 0, "B": 0}
        self.actions: list[Callable[[], Awaitable[None]]] = []
        self.curator_task: asyncio.Task | None = None
        self.embedder: Embedder | None = None
        self.knowledge = WikiKnowledge(enabled=getattr(cfg, "wiki", True))   # shared cache across sessions
        self.fact_sheet = ""
        self.nli: StanceNLI | None = None
        self._fc_announced: set[str] = set()
        self._turn_jobs: dict[int, list[asyncio.Task]] = {}
        self._lag_warned = False
        self._wiki_warned = False
        self._wiki_trips_seen = 0
        self._sheet_names: list[str] = []
        self.tts: TTSEngine | None = None

    # ================================================================= lifecycle
    async def start(self) -> None:
        self.bus.bind(asyncio.get_running_loop())
        self.unpaused.set()
        self.bus.publish("system", text="Loading LLM(s) on the Apple GPU (first run downloads weights)..."
                         if self.cfg.backend == "mlx" else "Connecting to LLM server(s)...")
        await self.llm.init()
        self.bus.publish("system", text=f"LLM: {self.llm.describe()}")
        self.bus.publish("system", text=f"Loading embedder {self.cfg.embed_model} on {self.cfg.embed_device}...")
        self.embedder = await asyncio.to_thread(Embedder, self.cfg.embed_model, self.cfg.embed_device)
        nli_name = getattr(self.cfg, "stance_nli_model", "")
        if nli_name:
            try:
                self.nli = await asyncio.to_thread(StanceNLI, nli_name, self.cfg.embed_device)
                self.bus.publish("system", text=f"Side detector: {nli_name} (NLI, CPU)")
            except Exception as e:  # noqa: BLE001
                self.bus.publish("system", level="warn", text=f"NLI side detector unavailable ({e}); LLM-only")
        tts_on = self.cfg.tts
        self.cfg.tts = False
        self.tts = TTSEngine(self.cfg, self.bus)
        if tts_on:
            self.bus.publish("system", text="Loading Kokoro-82M...")
            msg = await asyncio.to_thread(self.tts.enable)
            self.bus.publish("system", text=msg)
        self.cfg.tts = self.tts.enabled

    async def open_session(self, topic: str | None = None, resume: str | None = None) -> None:
        await self._close_session()
        assert self.embedder is not None and self.tts is not None
        resumed = False
        if resume:
            sess = self.store.get_session(resume)
            if sess is None:
                raise ValueError(f"no session {resume}")
            self.sid, topic, resumed = resume, sess["topic"], True
            meta = sess["meta"]
            for k, d in (meta.get("profiles") or {}).items():
                if k in self.profiles:
                    for f in ("name", "voice", "speed", "persona", "max_words", "min_words"):
                        if f in d:
                            setattr(self.profiles[k], f, d[f])
            self.names.update({k: p.name for k, p in self.profiles.items()})
        else:
            assert topic
            self.sid = self.store.create_session(topic)
        self.mem = MemorySystem(self.cfg, self.store, self.sid, self.embedder, self.names)
        self.grounder = Grounder(self.mem, self.knowledge)
        self.moderator = Moderator(self.cfg, self.llm, self.mem, self.bus, self.profiles, self.util_sampling)
        self.curator = Curator(self.cfg, self.llm, self.mem, self.bus, self.util_sampling, self.profiles,
                               lambda: self.moderator.resolution)
        self.planner = TurnPlanner(self.cfg, self.llm, self.mem, self.profiles)
        self.planner.nli = self.nli
        self.planner.hyp_fn = self.moderator.hypotheses
        self.moderator.nli = self.nli
        self._turn_jobs = {}
        self._fc_announced = set()
        self.factchecker = FactChecker(self.llm, self.mem, [p.name for p in self.profiles.values()],
                                       stale_after=getattr(self.cfg, "stale_after_turns", 4),
                                       knowledge=self.knowledge)
        self.factchecker.nli = self.nli
        self._bg_tasks: set[asyncio.Task] = set()

        def _on_extracted(turn: Turn) -> None:
            n, r, ex = self.mem.turn_restatement(turn.turn_no)
            self.moderator.monitor.set_restatement(turn.turn_no, n, r, ex)
        self.curator.on_extracted = _on_extracted
        self.agents = {
            "A": Debater(self.profiles["A"], self.profiles["B"], self.llm, self.mem, self.grounder, pin=0),
            "B": Debater(self.profiles["B"], self.profiles["A"], self.llm, self.mem, self.grounder, pin=1),
        }
        self.tts.session_id = self.sid
        self.next_turn_no = self.mem.now_turn + 1
        self.interjections.clear()
        self.fact_notes = {"A": [], "B": []}
        self.fact_sheet = ""
        self.nli: StanceNLI | None = None
        self._fc_announced: set[str] = set()
        self._turn_jobs: dict[int, list[asyncio.Task]] = {}
        self._lag_warned = False
        self._wiki_warned = False
        self._wiki_trips_seen = 0
        self._sheet_names: list[str] = []
        if resumed and self.store.get_session(self.sid)["meta"].get("moderator"):
            self.moderator.load_state(self.store.get_session(self.sid)["meta"]["moderator"])
            self.fact_sheet = self.store.get_session(self.sid)["meta"].get("fact_sheet", "")
            last = [t for t in self.mem.working.window() if t.speaker in ("A", "B")]
            self.last_speaker = last[-1].speaker if last else None
            self.next_override = None
        else:
            self.bus.publish("system", text="Moderator is framing the resolution and agenda...")
            await self.moderator.frame(topic or "")
            self.store.update_session(self.sid, resolution=self.moderator.resolution)
            self.last_speaker = None
        if not self.fact_sheet:
            await self._build_fact_sheet()
        self._sync_agents()
        self.curator_task = asyncio.create_task(self.curator.worker())
        self.bus.publish("session", session_id=self.sid, topic=topic, resolution=self.moderator.resolution,
                         definitions=self.moderator.definitions, resumed=resumed,
                         debaters={k: {"name": p.name, "side": p.side, "anchor": p.stance_anchor, "voice": p.voice}
                                   for k, p in self.profiles.items()},
                         agenda=[q for _, q in self.moderator.pending()])
        if resumed:
            if len(self.mem.pending_evicted) >= self.cfg.summarize_every:
                self.curator.enqueue("consolidate")
            await self._moderator_say(f"Welcome back. We resume on: {self.moderator.sub_question()}")
        else:
            await self._moderator_say(self.moderator.welcome_line())
            self.next_override = self.moderator.first_speaker
        self._save_state()

    def _sync_agents(self) -> None:
        for a in self.agents.values():
            a.resolution = self.moderator.resolution
            a.definitions = self.moderator.definitions
            a.reference = self.fact_sheet
            a.knowledge = self.knowledge if self.knowledge.enabled else None

    async def _build_fact_sheet(self) -> None:
        """Ground the debate in retrieved facts before the first word is spoken."""
        if not self.knowledge.enabled:
            return
        self.bus.publish("system", text="Retrieving reference facts from Wikipedia...")
        try:
            ents = await self.llm.complete_json(
                [{"role": "system", "content": P.ENTITY_SYSTEM},
                 {"role": "user", "content": f"Resolution: {self.moderator.resolution}"}],
                P.ENTITY_SCHEMA, self.util_sampling, name="entities", pin=0)
            names = [str(x) for x in (ents or {}).get("entities", []) if str(x).strip()]
            self._sheet_names = names
            self.fact_sheet = await self.knowledge.build_sheet(names)   # partial results kept on slow networks
        except Exception as e:  # noqa: BLE001 — offline is fine, the debate just runs ungrounded
            self.bus.publish("system", level="warn", text=f"reference facts unavailable ({type(e).__name__})")
            self.fact_sheet = ""
        self.nli: StanceNLI | None = None
        self._fc_announced: set[str] = set()
        self._turn_jobs: dict[int, list[asyncio.Task]] = {}
        self._lag_warned = False
        self._wiki_warned = False
        self._wiki_trips_seen = 0
        self._sheet_names: list[str] = []
        if self.fact_sheet:
            self.bus.publish("system", text="Reference facts:\n" + self.fact_sheet)
        elif self.knowledge.enabled:
            self.bus.publish("system", level="warn", text="no reference facts retrieved (check internet access)")

    async def _close_session(self) -> None:
        if self.curator_task:
            self.curator_task.cancel()
            try:
                await self.curator_task
            except asyncio.CancelledError:
                pass
            self.curator_task = None
        if self.tts:
            self.tts.flush()

    def _save_state(self) -> None:
        if not self.sid:
            return
        self.store.update_session(self.sid, meta={
            "moderator": self.moderator.state(),
            "fact_sheet": self.fact_sheet,
            "profiles": {k: {"name": p.name, "voice": p.voice, "speed": p.speed, "persona": p.persona,
                             "max_words": p.max_words, "min_words": p.min_words} for k, p in self.profiles.items()},
        })

    def snapshot(self) -> dict[str, Any]:
        if not self.sid:
            return {"session_id": None}
        return {
            "session_id": self.sid, "resolution": self.moderator.resolution,
            "definitions": self.moderator.definitions, "phase": self.moderator.phase(),
            "question": self.moderator.sub_question(), "round": self.moderator.rounds(),
            "next_turn": self.next_turn_no, "paused": not self.unpaused.is_set(),
            "tts": bool(self.tts and self.tts.enabled),
            "debaters": {k: {"name": p.name, "side": p.side, "anchor": p.stance_anchor, "voice": p.voice,
                             "speed": p.speed, "max_words": p.max_words, "sampling": vars(p.sampling)}
                         for k, p in self.profiles.items()},
            "agenda": [q for _, q in self.moderator.pending()],
            "memory": {"records": len(self.mem.cache), "curator": dict(self.curator.stats)},
        }

    def transcript(self, limit: int = 50) -> list[dict[str, Any]]:
        return [{"turn_no": t.turn_no, "speaker": t.speaker, "name": t.name, "kind": t.kind, "text": t.text,
                 "phase": t.phase, "flags": t.flags, "ts": t.ts} for t in self.store.recent_turns(self.sid, limit)]

    async def shutdown(self) -> None:
        await self._close_session()
        if self.tts:
            self.tts.shutdown()
        await self.llm.close()
        await self.knowledge.close()

    # ================================================================= main loop
    async def run(self) -> None:
        cmd_task = asyncio.create_task(self._command_loop())
        try:
            while not self.stopped:
                await self.unpaused.wait()
                if self.stopped:
                    break
                while self.actions:
                    await self.actions.pop(0)()
                if self.stopped:
                    break
                if not self.unpaused.is_set():
                    continue
                if self.moderator.pivot_due() and not self.interjections:
                    line, first = await self.moderator.pivot()
                    self._save_state()
                    await self._moderator_say(line)
                    self.next_override = first
                speaker = self._next_speaker()
                await self._wait_backlog()
                await self._wait_memory()
                if self.stopped or not self.unpaused.is_set() or self.actions:
                    self.next_override = self.next_override or speaker
                    continue
                self._preempted = False
                self.gen_task = asyncio.create_task(self._agent_turn(speaker))
                try:
                    await self.gen_task
                except asyncio.CancelledError:
                    if not self._preempted:
                        raise
                    self.bus.publish("turn_cancelled", turn_no=self.current_turn_no, speaker=speaker)
                    self.next_override = self.next_override or speaker
                except LLMError as e:
                    self.bus.publish("system", level="error", text=f"LLM error: {e} — retrying in 3s")
                    self.next_override = speaker
                    await asyncio.sleep(3)
                finally:
                    self.gen_task = None
                    self.current_turn_no = None
        finally:
            cmd_task.cancel()

    def _next_speaker(self) -> str:
        if self.next_override:
            s, self.next_override = self.next_override, None
            return s
        return "B" if self.last_speaker == "A" else "A"

    async def _wait_memory(self) -> None:
        """Bounded memory lag. The debate may not run more than `memory_max_lag` turns ahead of memory
        extraction and fact checks. Without this, a single GPU worker has zero idle time between turns, so
        background work starves (a run with 50 turns extracted 4 memories). While this waits, no debater job
        is queued, so background jobs get the GPU uninterrupted. With TTS on, the wait overlaps playback."""
        lag = getattr(self.cfg, "memory_max_lag", 2)
        budget = getattr(self.cfg, "memory_wait_s", 30.0)
        if lag < 0:
            return
        target = self.next_turn_no - lag
        loop = asyncio.get_running_loop()
        deadline = loop.time() + budget
        while not self.stopped and self.unpaused.is_set() and not self.actions:
            busy = any(t <= target for t in self.curator.pending_turns) or any(
                not j.done() for n, jobs in self._turn_jobs.items() if n <= target for j in jobs)
            if not busy:
                return
            if loop.time() > deadline:
                # the first turns overlap the fact-sheet build and model warm-up: a lag there is expected
                if not self._lag_warned and self.next_turn_no > 8:
                    self._lag_warned = True
                    self.bus.publish("system", level="warn",
                                     text="memory is lagging behind the debate; continuing (consider a smaller "
                                          "util model, TTS on, or a larger memory_wait_s)")
                return
            await asyncio.sleep(0.1)
        for n in [n for n in self._turn_jobs if n < target - 4]:
            del self._turn_jobs[n]

    async def _wait_backlog(self) -> None:
        while (self.tts and self.tts.enabled and not self.stopped and self.unpaused.is_set() and not self.actions
               and self.tts.backlog_turns() > self.cfg.max_audio_backlog_turns):
            await asyncio.sleep(0.1)

    # ================================================================= turns
    def _record(self, turn: Turn) -> None:
        self.mem.record_turn(turn)
        self.next_turn_no = turn.turn_no + 1
        if len(self.mem.pending_evicted) >= self.cfg.summarize_every:
            self.curator.enqueue("consolidate")

    async def _moderator_say(self, text: str, kind: str = "moderator") -> Turn:
        speaker = "USER" if kind == "audience" else "MOD"
        name = "Audience member" if speaker == "USER" else "Moderator"
        turn = Turn(self.next_turn_no, speaker, kind, text, name=name, phase=self.moderator.phase())
        self._record(turn)
        self.bus.publish("turn_start", turn_no=turn.turn_no, speaker=speaker, name=name, side="",
                         phase=turn.phase, question=self.moderator.sub_question())
        self.bus.publish("sentence", turn_no=turn.turn_no, speaker=speaker, text=text, flags=[])
        self.bus.publish("turn_end", turn_no=turn.turn_no, speaker=speaker, meta={}, flags=[])
        if self.tts and self.cfg.narrate_moderator:
            spoken = text if speaker == "MOD" else f"A question from the audience. {text}"
            self.tts.say(speakable(spoken), self.cfg.moderator_voice, 1.0, turn.turn_no, speaker)
        return turn

    async def _agent_turn(self, key: str) -> None:
        prof, agent = self.profiles[key], self.agents[key]
        turn_no = self.next_turn_no
        self.current_turn_no = turn_no
        inter_key = key if key in self.interjections else ("*" if "*" in self.interjections else None)
        inter = self.interjections.pop(inter_key) if inter_key else None
        mod_nudges, fact_notes = self.moderator.pop_nudges(key), self.fact_notes[key]
        nudges = mod_nudges + fact_notes
        self.fact_notes[key] = []
        phase = self.moderator.phase()
        sentences: list[str] = []
        flags: list[str] = []
        bad_cites: list[int] = []
        bad_mem: list[int] = []
        bad_quote = False
        selfref = False
        date_fixes: list[str] = []
        repaired: list[int] = []
        meta: dict[str, Any] = {}
        self.bus.publish("turn_start", turn_no=turn_no, speaker=key, name=prof.name, side=prof.side,
                         phase=phase, question=self.moderator.sub_question())
        try:
            brief = self.moderator.phase_brief(key)
            agent.phase = phase
            plan, spent = "", ""
            if getattr(self.cfg, "plan_turns", True):
                plan = await self.planner.plan(key, brief, self.moderator.sub_question(), self.moderator.resolution,
                                               next((t for t in reversed(self.mem.working.window())
                                                     if t.speaker not in (key, "MOD", "USER")), None),
                                               pin=agent.pin)
                spent = self.planner.spent_block(key)
                if plan:
                    self.bus.publish("think", turn_no=turn_no, speaker=key, text=f"[plan]\n{plan}\n")
            async for ev in agent.speak(turn_no, brief, nudges, inter, plan=plan, spent=spent):
                if ev.kind == "think":
                    self.bus.publish("think", turn_no=turn_no, speaker=key, text=ev.text)
                elif ev.kind == "sentence":
                    sentences.append(ev.text)
                    flags += ev.flags
                    bad_cites += ev.meta.get("bad_cites", [])
                    bad_mem += ev.meta.get("bad_memrefs", [])
                    bad_quote = bad_quote or ev.meta.get("bad_quote", False)
                    repaired += ev.meta.get("repaired_from", [])
                    selfref = selfref or "self_reference_fixed" in ev.flags
                    date_fixes += [f.split(":", 1)[1] for f in ev.flags if f.startswith("date_corrected:")]
                    self.bus.publish("sentence", turn_no=turn_no, speaker=key, text=ev.text, flags=ev.flags)
                    if self.tts:
                        self.tts.say(speakable(ev.text), prof.voice, prof.speed, turn_no, key)
                else:
                    meta = ev.meta
        except asyncio.CancelledError:
            if inter is not None and inter_key is not None:  # nothing is lost on barge-in / pause
                self.interjections.setdefault(inter_key, inter)
            self.moderator.nudges[key] = mod_nudges + self.moderator.nudges[key]
            self.fact_notes[key] = fact_notes + self.fact_notes[key]
            if self.tts:
                self.tts.drop_turn(turn_no)
            raise
        text = " ".join(sentences).strip()
        if not text:
            self.bus.publish("system", level="warn", text=f"{prof.name} produced an empty turn; skipping.")
            self.last_speaker = key
            return
        turn = Turn(turn_no, key, "agent", text, name=prof.name, phase=phase, flags=sorted(set(flags)))
        self._record(turn)
        self.last_speaker = key
        self.current_turn_no = None
        for n in dict.fromkeys(bad_cites):
            self.fact_notes[key].append(P.NUDGE_CITATION.format(t=turn_no, bad=n))
        for n in dict.fromkeys(bad_mem):
            self.fact_notes[key].append(P.NUDGE_MEMREF.format(t=turn_no, bad=n))
        if bad_quote:
            self.fact_notes[key].append(P.NUDGE_QUOTE.format(t=turn_no))
        elif repaired:
            self.fact_notes[key].append(P.NUDGE_REPAIRED.format(t=turn_no, src=repaired[0]))
        if selfref:
            self.fact_notes[key].append(P.NUDGE_SELFREF.format(t=turn_no, name=prof.name))
        if date_fixes:
            self.fact_notes[key].append(P.NUDGE_DATE_FIXED.format(t=turn_no, fixes="; ".join(dict.fromkeys(date_fixes))))
        if agent.dropped:
            self.fact_notes[key].append(P.NUDGE_DROPPED.format(n=len(agent.dropped), example=agent.dropped[0][:120]))
        self.mem.mark_challenges_shown(agent.last_shown_challenges)
        self.bus.publish("turn_end", turn_no=turn_no, speaker=key, meta=meta, flags=turn.flags)
        if agent.dropped:   # after turn_end so the notice prints on its own line
            self.bus.publish("moderation", kind="dropped_repeats", agent=key, turn_no=turn_no,
                             example=f"{len(agent.dropped)} repeated sentence(s) cut: {agent.dropped[0][:90]}")
        for job in ((self._ground_facts(turn),) if self.knowledge.available() else ()) + (
                (self._factcheck(turn),) if has_specifics(text, [p.name for p in self.profiles.values()]) else ()):
            t = asyncio.create_task(job)
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)
            self._turn_jobs.setdefault(turn_no, []).append(t)
        # memory jobs (background)
        self.curator.enqueue("extract", turn)
        self.agent_turn_counts[key] += 1
        if self.cfg.reflect_every and self.agent_turn_counts[key] % self.cfg.reflect_every == 0:
            self.curator.enqueue("reflect", key)
        # moderation
        assert self.embedder is not None
        emb = (await asyncio.to_thread(self.embedder.encode, [text]))[0]
        line = self.moderator.after_agent_turn(turn, emb)
        self._save_state()
        if line:
            await self._moderator_say(line)
        if self.cfg.judge_every_rounds and self.moderator.agent_turns % (2 * self.cfg.judge_every_rounds) == 0:
            asyncio.create_task(self.judge())

    async def _ground_facts(self, turn: Turn) -> None:
        """Deterministic, source-grounded checks (Wikipedia; no GPU): wrong dates and invented organisations."""
        key = turn.speaker
        opp = "B" if key == "A" else "A"
        if not self.fact_sheet and self._sheet_names:
            for n in self._sheet_names:              # finish the startup lookups in the background
                if self.knowledge.cached(n) is None:
                    asyncio.ensure_future(self.knowledge.lookup(n))
            late = self.knowledge.sheet_from_cache(self._sheet_names)
            if late:
                self.fact_sheet = late
                self._sync_agents()
                self._save_state()
                self.bus.publish("system", text="Reference facts (retrieved late):\n" + late)
        try:
            mism, unknown = await self.knowledge.observe(turn.text)
        except Exception:  # noqa: BLE001
            return
        if self.knowledge.trips > self._wiki_trips_seen:
            self._wiki_trips_seen = self.knowledge.trips
            self.bus.publish("system", level="warn", text="Wikipedia temporarily unreachable "
                             f"({self.knowledge.disabled_reason or 'network error'}); retrying in 2 minutes")
        for phrase, said, actual, title in mism:
            claim, corr = f"{phrase} ({said})", f"{title} took place in {actual}"
            self.fact_notes[key].append(P.NUDGE_FACT_OWN.format(t=turn.turn_no, claim=claim, correction=corr))
            self.fact_notes[opp].append(P.NUDGE_FACT_OPP.format(t=turn.turn_no, opp=self.profiles[key].name,
                                                                claim=claim, correction=corr))
            self.mem.mark_disputed(turn.turn_no, phrase, corr)
            self.bus.publish("factcheck", turn_no=turn.turn_no, speaker=key, claim=claim,
                             correction=f"{corr} (Wikipedia)")
        for name in unknown:
            self.fact_notes[key].append(P.NUDGE_UNKNOWN_ENTITY.format(t=turn.turn_no, name=name))
            self.bus.publish("factcheck", turn_no=turn.turn_no, speaker=key, claim=name,
                             correction="no Wikipedia record found; possibly invented")

    async def _factcheck(self, turn: Turn) -> None:
        key = turn.speaker
        opp = "B" if key == "A" else "A"
        errors = await self.factchecker.check(turn, self.profiles[key].name)
        if self.mem.now_turn - turn.turn_no > getattr(self.cfg, "stale_after_turns", 4):
            errors = []   # too late to steer the debate (the memory record is still marked disputed)
        for e in errors:
            if e.get("kind") == "unverified":
                self.fact_notes[key].append(P.NUDGE_UNVERIFIED.format(t=turn.turn_no, claim=e["claim"],
                                                                      title=e.get("title") or "no match"))
                correction = f"no record found (searched Wikipedia: {e.get('title') or 'no match'}); possibly invented"
            else:
                self.fact_notes[key].append(P.NUDGE_FACT_OWN.format(t=turn.turn_no, claim=e["claim"],
                                                                    correction=e["correction"]))
                self.fact_notes[opp].append(P.NUDGE_FACT_OPP.format(t=turn.turn_no, opp=self.profiles[key].name,
                                                                    claim=e["claim"], correction=e["correction"]))
                correction = e["correction"]
            tag = f"{e.get('kind')}:{e['claim'][:60].lower()}"
            if tag not in self._fc_announced:      # repeats re-notify the debater, but print only once
                self._fc_announced.add(tag)
                self.bus.publish("factcheck", turn_no=turn.turn_no, speaker=key, claim=e["claim"],
                                 correction=correction)

    def _preempt(self, force: bool = False) -> bool:
        t = self.gen_task
        if t is None or t.done() or self.current_turn_no is None:
            return False
        if not force and self.tts and self.tts.enabled and self.tts.has_started(self.current_turn_no):
            return False  # already audible: let it finish, the interjection is handled next
        self._preempted = True
        t.cancel()
        return True

    # ================================================================= judge
    async def judge(self) -> None:
        turns = self.store.recent_turns(self.sid, 12)
        body = "\n".join(f"[T{t.turn_no}] {self.mem.label(t.speaker, t.name)}"
                         f"{' (' + t.speaker + ')' if t.speaker in ('A', 'B') else ''}: {t.text}"
                         + (f"  <fact-check flags: {', '.join(t.flags)}>" if t.flags else "") for t in turns)
        self.bus.publish("system", text="Judge is deliberating...")
        out = await self.llm.complete_json(
            [{"role": "system", "content": P.JUDGE_SYSTEM},
             {"role": "user", "content": f"Resolution: {self.moderator.resolution}\n"
                                         f"A = {self.profiles['A'].name} ({self.profiles['A'].side}), "
                                         f"B = {self.profiles['B'].name} ({self.profiles['B'].side})\n\n{body}"}],
            P.JUDGE_SCHEMA, self.judge_sampling, name="judge", priority=1)
        self.bus.publish("judge", result=out or {}, names=dict(self.names))

    # ================================================================= commands
    async def _command_loop(self) -> None:
        while True:
            line = await self.cmd_q.get()
            try:
                res = self.handle_command(line)
            except Exception as e:  # noqa: BLE001
                res = f"error: {e}"
            if res:
                self.bus.publish("system", text=res)

    def submit(self, line: str) -> None:
        self.cmd_q.put_nowait(line)

    def _target(self, tok: str) -> str | None:
        t = tok.strip().lower()
        for k, p in self.profiles.items():
            if t in (k.lower(), p.name.lower()):
                return k
        return None

    def _queue_interjection(self, target: str, text: str, kind: str) -> None:
        async def act() -> None:
            turn = await self._moderator_say(text, kind=kind)
            self.interjections[target] = turn
            if target in ("A", "B"):
                self.next_override = target
        self.actions.append(act)
        self._preempt()

    def handle_command(self, line: str) -> str:
        line = line.strip()
        if not line:
            return ""
        if not line.startswith("/"):
            self._queue_interjection("*", line, "moderator_user")
            return "moderator note queued"
        parts = line[1:].split(maxsplit=1)
        cmd, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else "")
        words = arg.split()

        if cmd in ("help", "h", "?"):
            return HELP
        if cmd == "ask":
            if len(words) < 2 or not (k := self._target(words[0])):
                return "usage: /ask <A|B|name> <question>"
            self._queue_interjection(k, arg.split(maxsplit=1)[1], "audience")
            return f"question queued for {self.profiles[k].name}"
        if cmd == "mod":
            if not arg:
                return "usage: /mod <instruction>"
            self._queue_interjection("*", arg, "moderator_user")
            return "moderator instruction queued"
        if cmd == "pause":
            self.unpaused.clear()
            self._preempt(force=True)
            if self.tts:
                self.tts.flush()
            return "paused (/play to continue)"
        if cmd in ("play", "continue", "resume", "go"):
            self.unpaused.set()
            return "resumed"
        if cmd in ("stop", "quit", "exit"):
            self.stopped = True
            self._preempt(force=True)
            if self.tts:
                self.tts.flush()
            self.unpaused.set()
            return "stopping..."
        if cmd == "set":
            groups = {"a": ["A"], "b": ["B"], "both": ["A", "B"], "all": ["A", "B"],
                      "curator": ["curator"], "judge": ["judge"]}
            targets = ["A", "B"]
            if words and (words[0].lower() in groups or self._target(words[0])):
                targets = groups.get(words[0].lower()) or [self._target(words[0])]  # type: ignore[list-item]
                words = words[1:]
            if len(words) != 2:
                return "usage: /set [A|B|both|curator|judge] <param> <value>"
            out = []
            for t in targets:
                s = (self.profiles[t].sampling if t in self.profiles else
                     self.util_sampling if t == "curator" else self.judge_sampling)
                out.append(f"{self.profiles[t].name if t in self.profiles else t}: {s.set(words[0], words[1])}")
            return "; ".join(out) + " (applies from the next turn)"
        if cmd in ("params", "get"):
            return "\n".join([f"{p.name}: {p.sampling.describe()}" for p in self.profiles.values()] +
                             [f"curator: {self.util_sampling.describe()}", f"judge: {self.judge_sampling.describe()}"])
        if cmd == "tts":
            if not self.tts:
                return "TTS not initialised"
            on = parse_bool(arg or ("off" if self.tts.enabled else "on"))
            msg = self.tts.enable() if on else self.tts.disable()
            self.cfg.tts = self.tts.enabled
            return msg
        if cmd == "plan":
            self.cfg.plan_turns = parse_bool(arg or ("off" if getattr(self.cfg, "plan_turns", True) else "on"))
            return f"turn planner: {'on' if self.cfg.plan_turns else 'off'}"
        if cmd == "think":
            self.cfg.show_thinking = parse_bool(arg or ("off" if self.cfg.show_thinking else "on"))
            return f"show reasoning: {'on' if self.cfg.show_thinking else 'off'} (CoT itself: /set <A|B> think on|off)"
        if cmd == "voice":
            if len(words) != 2:
                return "usage: /voice <A|B|mod> <kokoro_voice>"
            if words[0].lower() in ("mod", "moderator"):
                self.cfg.moderator_voice = words[1]
                return f"moderator voice = {words[1]}"
            k = self._target(words[0])
            if not k:
                return "unknown debater"
            self.profiles[k].voice = words[1]
            self._save_state()
            return f"{self.profiles[k].name} voice = {words[1]}"
        if cmd in ("speed", "words", "name", "persona"):
            if len(words) < 2 or not (k := self._target(words[0])):
                return f"usage: /{cmd} <A|B> <value>"
            p, val = self.profiles[k], arg.split(maxsplit=1)[1].strip()
            if cmd == "speed":
                p.speed = min(2.0, max(0.5, float(val)))
            elif cmd == "words":
                p.max_words = min(400, max(30, int(val)))
                p.min_words = max(20, p.max_words // 2)
            elif cmd == "name":
                p.name = val
                self.names[k] = val
            else:
                p.persona = val
            self._save_state()
            return f"{p.name}: {cmd} updated"
        if cmd == "next":
            self.moderator.force_pivot = True
            return "will pivot to the next sub-question after the current turn"
        if cmd == "agenda":
            if words and words[0].lower() == "add" and len(words) > 1:
                self.moderator.add_question(arg.split(maxsplit=1)[1])
                return "added to agenda"
            pend = self.moderator.pending()
            return (f"current: {self.moderator.sub_question()} [{self.moderator.phase()}]\nupcoming:\n" +
                    "\n".join(f"  {i}. {q}" for i, (_, q) in enumerate(pend, 1)))
        if cmd == "swap":
            async def act() -> None:
                a, b = self.profiles["A"], self.profiles["B"]
                a.side, b.side = b.side, a.side
                a.stance_anchor, b.stance_anchor = b.stance_anchor, a.stance_anchor
                self.moderator.force_pivot = True
                await self._moderator_say(P.MOD_LINES["swap"].format(a=a.name, a_side=a.side.lower(),
                                                                     b=b.name, b_side=b.side.lower()))
                self._save_state()
            self.actions.append(act)
            self._preempt()
            return "sides will swap before the next turn"
        if cmd == "judge":
            asyncio.create_task(self.judge())
            return ""
        if cmd == "memory":
            k = self._target(words[0]) if words else None
            lines = [f"fact-check: {self.factchecker.stats}",
                     f"wikipedia: {self.knowledge.stats} (available={self.knowledge.available()}, "
                     f"breaker trips={self.knowledge.trips})",
                     f"stance checks: {self.moderator.stance_stats} | stale background jobs dropped: "
                     f"{getattr(self.llm, 'skipped', 0)}",
                     f"curator: {self.curator.stats} | memories: {len(self.mem.cache)} | "
                     f"working: {len(self.mem.working.turns)} turns/{self.mem.working.tokens()} tok | "
                     f"pending summary: {len(self.mem.pending_evicted)} turns"]
            for who, d in self.mem.scoreboard().items():
                lines.append(f"  {who}: " + ", ".join(f"{a}={b}" for a, b in sorted(d.items())))
            if k:
                lines.append(f"{self.profiles[k].name}'s private notes:")
                lines += [f"  - {m.text}" for m in self.mem.strategy_notes(k)] or ["  (none yet)"]
                lines.append("open challenges against them:")
                lines += [f"  - {self.mem.render(m)}" for m in self.mem.open_challenges(k)] or ["  (none)"]
            return "\n".join(lines)
        if cmd == "recall":
            k = self._target(words[0]) if words else None
            q = arg.split(maxsplit=1)[1] if k and len(words) > 1 else arg
            if not q:
                return "usage: /recall [A|B] <query>"
            rows = self.mem.retrieve(q, viewer=k or "A")
            return "\n".join(self.mem.render(m) for m in rows) or "(nothing relevant — retrieval abstained)"
        if cmd == "summary":
            return self.mem.summary_block() or "(no summary yet — needs more turns)"
        if cmd == "status":
            eps = ", ".join(f"{e.base_url}({e.inflight} inflight)" for e in self.llm.endpoints)
            return (f"session {self.sid} | next turn T{self.next_turn_no} | phase {self.moderator.phase()} | "
                    f"round {self.moderator.rounds()}\nquestion: {self.moderator.sub_question()}\n"
                    f"resolution: {self.moderator.resolution}\n"
                    + "\n".join(f"{p.name} [{p.side}] voice={p.voice} speed={p.speed} words<={p.max_words} | "
                                f"{p.sampling.describe()}" for p in self.profiles.values())
                    + f"\nTTS: {'on' if self.tts and self.tts.enabled else 'off'} "
                      f"(backlog {self.tts.backlog_turns() if self.tts else 0} turns) | paused: "
                      f"{not self.unpaused.is_set()} | engine: {eps}"
                    + "".join(f"\n  {k}: {v}" for k, v in getattr(self.llm, "stats", {}).items()))
        if cmd == "export":
            path = arg or f"debate_{self.sid}.md"
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.store.export_markdown(self.sid))
            return f"exported to {path}"
        if cmd == "sessions":
            return "\n".join(f"{sid}  turns={n}  {topic[:70]}" for sid, topic, n in self.store.list_sessions())
        if cmd in ("load", "topic"):
            if not arg:
                return f"usage: /{cmd} <{'session id' if cmd == 'load' else 'topic'}>"

            async def act() -> None:
                if cmd == "load":
                    await self.open_session(resume=arg.strip())
                else:
                    await self.open_session(topic=arg)
            self.actions.append(act)
            self._preempt(force=True)
            if self.tts:
                self.tts.flush()
            self.unpaused.set()
            return "switching session..."
        return f"unknown command /{cmd} — /help"
