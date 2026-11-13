"""Configuration objects: sampling params (runtime-mutable), agent profiles, app config."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


def parse_bool(v: str) -> bool:
    s = v.strip().lower()
    if s in ("1", "true", "on", "yes", "y"):
        return True
    if s in ("0", "false", "off", "no", "n"):
        return False
    raise ValueError(f"not a boolean: {v!r}")


PARAM_ALIASES = {
    "temp": "temperature", "t": "temperature",
    "topk": "top_k", "top-k": "top_k", "k": "top_k",
    "topp": "top_p", "top-p": "top_p", "p": "top_p",
    "minp": "min_p", "min-p": "min_p",
    "max": "max_tokens", "max_new_tokens": "max_tokens", "tokens": "max_tokens",
    "presence": "presence_penalty", "pp": "presence_penalty",
    "rep": "repetition_penalty", "repetition": "repetition_penalty", "rp": "repetition_penalty",
    "thinking": "think", "reasoning": "think", "cot": "think",
    "budget": "think_budget", "think_tokens": "think_budget",
    "dry": "dry_multiplier", "dry_mult": "dry_multiplier", "dry_len": "dry_allowed_length",
}

PARAM_BOUNDS = {
    "temperature": (0.0, 2.0), "top_p": (0.01, 1.0), "top_k": (-1, 1000), "min_p": (0.0, 1.0),
    "presence_penalty": (-2.0, 2.0), "repetition_penalty": (0.8, 2.0), "max_tokens": (64, 8192),
    "seed": (-1, 2**31 - 1), "think_budget": (0, 8192),
    "dry_multiplier": (0.0, 5.0), "dry_base": (1.0, 4.0), "dry_allowed_length": (1, 20),
}


@dataclass
class Sampling:
    """LLM decoding parameters. Defaults follow Qwen3 thinking-mode guidance, with a
    presence penalty to fight the repetition loops that long debates are prone to."""
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.6
    repetition_penalty: float = 1.05
    max_tokens: int = 1536          # thinking + answer budget
    think: bool = True              # Qwen3 enable_thinking (CoT)
    think_budget: int = 512         # max reasoning tokens before the answer is forced (0 = unlimited)
    # DRY ("Don't Repeat Yourself") sequence-repetition penalty against recent debate turns (0 = off).
    # Gentle on purpose: allowed_length 8 only blocks copying runs of ~6+ words. Short settings also
    # penalise names and terms ("Weimar Republic"), and Qwen escapes into Chinese synonyms.
    dry_multiplier: float = 0.6
    dry_base: float = 1.75
    dry_allowed_length: int = 8
    seed: int = -1                  # -1 = nondeterministic

    def payload(self, flavor: str = "vllm") -> dict[str, Any]:
        p: dict[str, Any] = {
            "temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
            "min_p": self.min_p, "presence_penalty": self.presence_penalty,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.think},
        }
        if flavor == "llamacpp":
            p["repeat_penalty"] = self.repetition_penalty
            if self.dry_multiplier > 0:   # llama.cpp has DRY built in (applies to the whole context)
                p.update(dry_multiplier=self.dry_multiplier, dry_base=self.dry_base,
                         dry_allowed_length=self.dry_allowed_length, dry_penalty_last_n=-1)
        else:
            p["repetition_penalty"] = self.repetition_penalty
        if self.seed >= 0:
            p["seed"] = self.seed
        return p

    def set(self, key: str, raw: str) -> str:
        key = PARAM_ALIASES.get(key.lower(), key.lower())
        valid = {f.name for f in fields(self)}
        if key not in valid:
            raise KeyError(f"unknown param '{key}'. valid: {', '.join(sorted(valid))}")
        cur = getattr(self, key)
        if isinstance(cur, bool):
            val: Any = parse_bool(raw)
        elif isinstance(cur, int):
            val = int(float(raw))
        else:
            val = float(raw)
        if key in PARAM_BOUNDS:
            lo, hi = PARAM_BOUNDS[key]
            if not (lo <= val <= hi):
                raise ValueError(f"{key} must be in [{lo}, {hi}]")
        setattr(self, key, val)
        return f"{key}={val}"

    def copy(self) -> "Sampling":
        return Sampling(**asdict(self))

    def describe(self) -> str:
        return (f"temp={self.temperature} top_p={self.top_p} top_k={self.top_k} min_p={self.min_p} "
                f"presence={self.presence_penalty} rep={self.repetition_penalty} "
                f"max_tokens={self.max_tokens} think={'on' if self.think else 'off'} budget={self.think_budget} "
                f"dry={self.dry_multiplier}/{self.dry_base}/{self.dry_allowed_length} seed={self.seed}")


@dataclass
class AgentProfile:
    key: str                 # "A" | "B"
    name: str
    side: str                # "PRO" | "CON"
    persona: str
    voice: str               # Kokoro voice id (first letter = language: a=US, b=UK, ...)
    speed: float = 1.0
    min_words: int = 70
    max_words: int = 160
    stance_anchor: str = ""
    sampling: Sampling = field(default_factory=Sampling)


DEFAULT_PERSONA_A = (
    "A meticulous analytic philosopher with a background in cognitive science. Calm, precise and "
    "quietly relentless. You love crisp distinctions, conceptual analysis and well-built thought "
    "experiments, and you often ask what exactly a term means before letting it carry weight. Dry humour. "
    "Known weakness you actively guard against: drifting into abstraction — so you ground every abstract "
    "point in one concrete, everyday example."
)
DEFAULT_PERSONA_B = (
    "A combative economic historian and former policy adviser. Pragmatic and empirically minded: you "
    "reason from incentives, institutions, second-order effects and historical precedent. Warm, fast and "
    "funny, with a taste for a vivid anecdote and a well-timed reductio ad absurdum. Known weakness you "
    "actively guard against: over-generalising from history — so you mark the limits of every analogy "
    "and never invent dates or figures."
)


def default_profiles() -> dict[str, AgentProfile]:
    return {
        "A": AgentProfile(key="A", name="Ada", side="PRO", persona=DEFAULT_PERSONA_A,
                          voice="af_heart", sampling=Sampling(temperature=0.75)),
        "B": AgentProfile(key="B", name="Basil", side="CON", persona=DEFAULT_PERSONA_B,
                          voice="bm_george", sampling=Sampling(temperature=0.85)),
    }


# Apple-silicon model presets (MLX 4/8-bit community conversions of Qwen3 reasoning models).
# Decode speed on Apple silicon is bounded by memory bandwidth / weight bytes, so model size is the
# main latency knob. "main" = debaters, "util" = memory curator / moderator / judge (background).
PRESETS: dict[str, dict[str, str | None]] = {
    "quality":  {"main": "mlx-community/Qwen3-8B-8bit",   "util": "mlx-community/Qwen3-4B-4bit"},    # >=32 GB
    "balanced": {"main": "mlx-community/Qwen3-8B-4bit",   "util": "mlx-community/Qwen3-4B-4bit"},    # >=24 GB (default)
    "fast":     {"main": "mlx-community/Qwen3-4B-4bit",   "util": "mlx-community/Qwen3-1.7B-4bit"},  # >=16 GB
    "tiny":     {"main": "mlx-community/Qwen3-1.7B-4bit", "util": "mlx-community/Qwen3-0.6B-4bit"},  # battery / 16 GB
}


@dataclass
class AppConfig:
    # --- LLM backend ---
    # "mlx"  : in-process MLX engine (default on Apple silicon: lowest latency, no HTTP hop)
    # "http" : any OpenAI-compatible server (vllm-metal, vllm-mlx, mlx_lm.server, llama-server)
    backend: str = "mlx"
    main_model: str = "mlx-community/Qwen3-8B-4bit"
    util_model: str | None = "mlx-community/Qwen3-4B-4bit"
    draft_model: str | None = None      # optional speculative-decoding draft for main (e.g. Qwen3-0.6B-4bit)
    num_draft_tokens: int = 3
    max_kv_size: int | None = None      # cap KV cache (rotating) to bound memory on 16 GB Macs
    prefill_step_size: int = 2048
    min_prefix_reuse: int = 32          # reuse a slot's KV cache when >= this many prompt tokens match
    endpoints: list[str] = field(default_factory=lambda: ["http://localhost:8000/v1"])
    api_key: str = "EMPTY"
    request_timeout: float = 600.0
    # --- storage / memory ---
    db_path: str = "debates.sqlite"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "cpu"           # keep the Apple GPU for the LLM; bge-small is a few ms/sentence on CPU
    working_turns: int = 6              # hot verbatim window (bounded history: anti-collusion, 2609.24967)
    working_token_budget: int = 2600
    summarize_every: int = 4            # evicted turns per level-0 summary
    l1_merge_every: int = 6             # level-0 summaries per level-1 compression
    retrieve_k: int = 6
    retrieval_min_sim: float = 0.55     # dense abstention threshold (bge cosine)
    retention_tau: float = 40.0         # Ebbinghaus decay scale in turns
    reflect_every: int = 8              # private strategy notes cadence (per agent turns)
    # --- debate dynamics ---
    judge_every_rounds: int = 0         # 0 = only on /judge
    min_rounds_before_pivot: int = 4    # early (non-scheduled) pivots only after this many rounds on a sub-question
    nudge_cooldown: int = 3             # own turns between private nudges to the same debater
    plan_turns: bool = True             # plan-then-speak: pick ONE novel, typed move before each turn
    language: str = "en"                # "en": ban CJK/full-width tokens in the MLX engine (Qwen code-switching)
    wiki: bool = True                   # ground dates/names in Wikipedia (fact sheet + date correction); needs internet
    stance_nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"   # side detector on CPU ("" = LLM-only)
    stale_after_turns: int = 4          # background stance/fact checks older than this are dropped
    memory_max_lag: int = 2             # debate may run at most N turns ahead of memory + fact checks (-1 = off)
    memory_wait_s: float = 30.0         # max wait per turn for memory to catch up
    novelty_sim: float = 0.84           # planned move rejected if this similar to an argument already made
    family_sim: float = 0.84            # claims this similar (same speaker) = the same argument re-stated
    # --- TTS ---
    tts: bool = True
    tts_backend: str = "mlx"            # "mlx" = mlx-audio Kokoro (Metal) | "torch" = kokoro on PyTorch MPS/CPU
    tts_model: str = "mlx-community/Kokoro-82M-bf16"
    tts_device: str = "mps"             # torch backend only
    audio_out: str | None = None        # archive WAVs here
    moderator_voice: str = "bf_emma"
    narrate_moderator: bool = True
    realtime_pacing: bool = True        # without a sound device, still pace turns to audio duration
    max_audio_backlog_turns: int = 1    # pre-generate at most N turns ahead of playback
    # --- interface ---
    show_thinking: bool = False
    serve: bool = False
    host: str = "0.0.0.0"
    port: int = 8765
