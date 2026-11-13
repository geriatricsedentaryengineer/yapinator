"""Streaming Kokoro TTS for macOS.

sentence -> [synth thread] --IPC--> [Kokoro process: mlx-audio on Metal] --> audio -> [player thread]
The player uses CoreAudio through `sounddevice`. Interrupts bump an epoch: queued audio is invalidated
instantly and playback stops. The LLM keeps generating the next turn while the current one plays."""
from __future__ import annotations

import base64
import itertools
import logging
import multiprocessing as mp
import os
import queue
import threading
import time

import numpy as np

from .config import AppConfig
from .events import EventBus
from .tts_worker import SR, serve

log = logging.getLogger("tts")


class TTSEngine:
    def __init__(self, cfg: AppConfig, bus: EventBus) -> None:
        self.cfg, self.bus = cfg, bus
        self.enabled = False
        self.session_id = "session"
        self._proc: mp.Process | None = None
        self._req_q = None
        self._res_q = None
        self._info = ""
        self._rid = itertools.count()
        self._synth_q: queue.Queue = queue.Queue()
        self._play_q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._epoch = 0
        self._pending: dict[int, int] = {}
        self._started: set[int] = set()
        self._dropped: set[int] = set()
        self._last_turn = -1
        self._seq = 0
        self._sd = None
        self._threads: list[threading.Thread] = []
        if cfg.tts:
            self.enable()

    # ---------------------------------------------------------------- lifecycle
    def _load(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = mp.get_context("spawn")
        self._req_q, self._res_q = ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=serve, name="kokoro-tts", daemon=True,
                                 args=(self._req_q, self._res_q, self.cfg.tts_backend,
                                       self.cfg.tts_model, self.cfg.tts_device))
        self._proc.start()
        try:
            msg = self._res_q.get(timeout=600)   # first run downloads the model + voices
        except queue.Empty as e:
            raise RuntimeError("Kokoro process did not start in time") from e
        if msg[0] != "ready":
            raise RuntimeError(msg[1])
        self._info = msg[1]
        try:
            import sounddevice as sd
            sd.query_devices(kind="output")
            self._sd = sd
        except Exception:  # noqa: BLE001
            self._sd = None

    def enable(self) -> str:
        try:
            self._load()
        except Exception as e:  # noqa: BLE001
            self.enabled = False
            return f"TTS unavailable: {e}"
        if not self._threads:
            for target in (self._synth_worker, self._play_worker):
                th = threading.Thread(target=target, daemon=True)
                th.start()
                self._threads.append(th)
        self.enabled = True
        out = "speakers (CoreAudio)" if self._sd else "no output device: paced, archive/WebSocket only"
        return f"TTS on ({self._info}; output: {out})"

    def disable(self) -> str:
        self.enabled = False
        self.flush()
        return "TTS off"

    def shutdown(self) -> None:
        self.flush()
        if self._proc is not None and self._proc.is_alive():
            try:
                self._req_q.put(None)
                self._proc.join(timeout=3)
            finally:
                if self._proc.is_alive():
                    self._proc.terminate()

    # ---------------------------------------------------------------- public API
    def say(self, text: str, voice: str, speed: float, turn_no: int, speaker: str) -> None:
        if not self.enabled or not text.strip():
            return
        with self._lock:
            self._pending[turn_no] = self._pending.get(turn_no, 0) + 1
            epoch = self._epoch
            self._seq += 1
            seq = self._seq
        self._synth_q.put((epoch, turn_no, speaker, text, voice, speed, seq))

    def backlog_turns(self) -> int:
        with self._lock:
            return sum(1 for c in self._pending.values() if c > 0)

    def has_started(self, turn_no: int) -> bool:
        with self._lock:
            return turn_no in self._started

    def drop_turn(self, turn_no: int) -> None:
        with self._lock:
            self._dropped.add(turn_no)

    def flush(self) -> None:
        with self._lock:
            self._epoch += 1
            self._pending.clear()
        for q in (self._synth_q, self._play_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if self._sd is not None:
            try:
                self._sd.stop()
            except Exception:  # noqa: BLE001
                pass

    # ---------------------------------------------------------------- workers
    def _done(self, turn_no: int, epoch: int) -> None:
        with self._lock:
            if epoch == self._epoch and turn_no in self._pending:
                self._pending[turn_no] -= 1
                if self._pending[turn_no] <= 0:
                    del self._pending[turn_no]

    def _stale(self, epoch: int, turn_no: int) -> bool:
        with self._lock:
            return epoch != self._epoch or turn_no in self._dropped

    def _synth(self, text: str, voice: str, speed: float) -> np.ndarray:
        if self._proc is None or not self._proc.is_alive():
            self._load()  # auto-restart a crashed Kokoro process
        rid = next(self._rid)
        self._req_q.put((rid, text, voice, speed))
        while True:
            msg = self._res_q.get(timeout=120)
            if msg[1] != rid:      # stale reply from a request abandoned by a timeout
                continue
            if msg[0] == "ok":
                return msg[2]
            raise RuntimeError(msg[2])

    def _synth_worker(self) -> None:
        while True:
            epoch, turn_no, speaker, text, voice, speed, seq = self._synth_q.get()
            if self._stale(epoch, turn_no):
                self._done(turn_no, epoch)
                continue
            try:
                audio = self._synth(text, voice, speed)
            except Exception as e:  # noqa: BLE001
                log.warning("kokoro failed: %s", e)
                self.bus.publish_threadsafe("system", level="warn", text=f"TTS error: {e}")
                audio = np.zeros(0, dtype=np.float32)
            self._play_q.put((epoch, turn_no, speaker, text, audio, seq))

    def _play_worker(self) -> None:
        while True:
            epoch, turn_no, speaker, text, audio, seq = self._play_q.get()
            if self._stale(epoch, turn_no) or audio.size == 0:
                self._done(turn_no, epoch)
                continue
            if turn_no != self._last_turn:
                audio = np.concatenate([np.zeros(int(0.35 * SR), dtype=np.float32), audio])
                self._last_turn = turn_no
            with self._lock:
                self._started.add(turn_no)
            self.bus.publish_threadsafe("speaking", turn_no=turn_no, speaker=speaker, text=text,
                                        duration=round(audio.size / SR, 2))
            if self.bus.audio_listeners > 0:
                pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
                self.bus.publish_threadsafe("audio", turn_no=turn_no, speaker=speaker, seq=seq, sample_rate=SR,
                                            pcm16_b64=base64.b64encode(pcm).decode("ascii"))
            if self.cfg.audio_out:
                self._archive(audio, turn_no, seq)
            if self._sd is not None:
                try:
                    self._sd.play(audio, SR)
                    self._sd.wait()
                except Exception as e:  # noqa: BLE001
                    log.warning("playback failed: %s", e)
            elif self.cfg.realtime_pacing:
                end = time.monotonic() + audio.size / SR
                while time.monotonic() < end and not self._stale(epoch, turn_no):
                    time.sleep(0.05)
            self._done(turn_no, epoch)

    def _archive(self, audio: np.ndarray, turn_no: int, seq: int) -> None:
        try:
            import soundfile as sf
            d = os.path.join(self.cfg.audio_out or ".", self.session_id)
            os.makedirs(d, exist_ok=True)
            sf.write(os.path.join(d, f"T{turn_no:05d}_{seq:07d}.wav"), audio, SR)
        except Exception as e:  # noqa: BLE001
            log.warning("archive failed: %s", e)
