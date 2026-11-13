"""Kokoro-82M synthesis in a separate process (spawned).

Isolation matters on Apple silicon: the LLM's MLX GPU worker and Kokoro each get their own Metal
context and Python interpreter, so speech synthesis never contends for the LLM thread's GIL or
command queue, and a TTS crash can't take the debate down.

backend "mlx"   -> mlx-audio Kokoro (Metal, fastest on Apple silicon)
backend "torch" -> hexgrad `kokoro` package on PyTorch MPS (or CPU)
"""
from __future__ import annotations

import os

SR = 24000
KOKORO_LANGS = set("abefhijpz")


def _lang(voice: str) -> str:
    return voice[0] if voice and voice[0] in KOKORO_LANGS else "a"


def serve(req_q, res_q, backend: str, model_id: str, device: str) -> None:  # runs in the child process
    import numpy as np
    try:
        if backend == "mlx":
            import mlx.core as mx
            from mlx_audio.tts.utils import load_model
            model = load_model(model_id)

            def synth(text: str, voice: str, speed: float) -> np.ndarray:
                chunks = []
                for r in model.generate(text=text, voice=voice, speed=speed, lang_code=_lang(voice)):
                    a = r.audio
                    if a is None:
                        continue
                    chunks.append(np.array(a.astype(mx.float32), dtype=np.float32).reshape(-1))
                return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            info = f"Kokoro-82M via mlx-audio ({model_id}) on Metal"
        else:
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            import torch
            from kokoro import KPipeline
            dev = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
            pipes: dict = {"a": KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=dev)}

            def synth(text: str, voice: str, speed: float) -> np.ndarray:
                lc = _lang(voice)
                if lc not in pipes:
                    pipes[lc] = KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M", model=pipes["a"].model)
                chunks = []
                for res in pipes[lc](text, voice=voice, speed=speed, split_pattern=r"\n+"):
                    a = getattr(res, "audio", None)
                    if a is None:
                        continue
                    if hasattr(a, "detach"):
                        a = a.detach().cpu().numpy()
                    chunks.append(np.asarray(a, dtype=np.float32).reshape(-1))
                return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            info = f"Kokoro-82M via PyTorch on {dev}"
        synth("Ready.", "af_heart", 1.0)   # warm-up (kernel compilation, voice download)
        res_q.put(("ready", info))
    except Exception as e:  # noqa: BLE001
        res_q.put(("fatal", f"{type(e).__name__}: {e}"))
        return
    while True:
        req = req_q.get()
        if req is None:
            break
        rid, text, voice, speed = req
        try:
            res_q.put(("ok", rid, synth(text, voice, speed)))
        except Exception as e:  # noqa: BLE001
            res_q.put(("err", rid, f"{type(e).__name__}: {e}"))
