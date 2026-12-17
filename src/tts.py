"""Lightweight CPU Text-to-Speech (Kokoro-82M) with pronunciation normalization."""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from src.config import Settings, settings

logger = logging.getLogger(__name__)

# Expand college/Nepali titles & acronyms so Kokoro pronounces them naturally
TTS_PRONUNCIATION_RULES = (
    (r"\bEr\.?\s+", "Engineer "),
    (r"\bDr\.?\s+", "Doctor "),
    (r"\bProf\.?\s+", "Professor "),
    (r"\bSr\.?\s+", "Senior "),
    (r"\bDy\.?\s+", "Deputy "),
    (r"\bHoD\b", "Head of Department"),
    (r"\bHOD\b", "Head of Department"),
    (r"\b(?:ANA|Ana)\b", "Anna"),
    (r"\bBCA-IT\b", "B C A I T"),
    (r"\bBCA\b", "B C A"),
    (r"\bBIT\b", "B I T"),
    (r"\bBBA\b", "B B A"),
    (r"\bBBS\b", "B B S"),
    (r"\bBASW\b", "B A S W"),
    (r"\bMAMCJ\b", "M A M C J"),
    (r"\bKCC\b", "K C C"),
    (r"\bRMC\b", "R M C"),
    (r"\bSQC\b", "S Q C"),
    (r"\bSDSN\b", "S D S N"),
    (r"\bIAESTE\b", "I A E S T E"),
    (r"\bFoST\b", "Faculty of Science and Technology"),
    (r"\bPU\b", "Purbanchal University"),
    (r"\bK\.C\.?\b", "K C"),
    (r"\badmin@kcc\.edu\.np\b", "admin at k c c dot e d u dot n p"),
    (r"https?://(?:www\.)?kcc\.edu\.np/?", "k c c dot e d u dot n p"),
    (r"\b\+2\b", "plus two"),
)


def prepare_text_for_speech(text: str) -> str:
    s = (text or "").strip()
    for pat, repl in TTS_PRONUNCIATION_RULES:
        s = re.sub(pat, repl, s)
    # Format phone numbers with brief pauses so they aren't read as billion-digit numbers
    s = re.sub(r"\b986-?0352875\b", "9 8 6, 0 3 5, 2 8 7 5", s)
    s = re.sub(r"\b(?:977-1-|01-)?4530239\b", "0 1, 4 5 3, 0 2 3 9", s)
    s = re.sub(r"\b4537093\b", "4 5 3, 7 0 9 3", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class TextToSpeechService:
    """Kokoro-82M neural TTS on CPU (0 GB VRAM) with Windows SAPI fallback."""

    def __init__(self, cfg: Settings = settings, gpu_lock: Optional[threading.Lock] = None) -> None:
        self.cfg = cfg
        self._pipeline = None
        self._voice_ref = cfg.tts_voice
        self._device = "unknown"
        self._mode = "kokoro"
        self._last_error: Optional[str] = None
        self._lock = threading.Lock()
        self._gpu_lock = gpu_lock or threading.Lock()

    def status(self) -> Dict[str, object]:
        return {
            "status": "ready" if self._pipeline is not None else "lazy",
            "mode": self._mode,
            "voice": self.cfg.tts_voice,
            "device": self._device,
            "detail": self._last_error,
        }

    def preload(self) -> None:
        self._load_model()

    def _load_model(self) -> None:
        if self._pipeline is not None:
            return
        with self._lock:
            if self._pipeline is not None:
                return
            import torch
            from kokoro import KPipeline
            from kokoro.model import KModel

            self._device = self.cfg.tts_device
            if self._device == "cuda" and not torch.cuda.is_available():
                self._device = "cpu"
            torch.set_num_threads(max(1, min(6, os.cpu_count() or 4)))
            local_model = self._load_local_kokoro_model(KModel)
            with self._gpu_lock:
                local_model = local_model.to(self._device).eval()
                self._pipeline = KPipeline(
                    lang_code=self.cfg.tts_lang_code,
                    repo_id="hexgrad/Kokoro-82M",
                    model=local_model,
                    device=self._device,
                )
                # Warm up G2P/misaki + neural vocoder once so first visitor reply has zero cold-start lag
                for _ in self._pipeline("Namaste.", voice=self._voice_ref, speed=self.cfg.tts_speed):
                    break
                if self._device == "cuda":
                    torch.cuda.empty_cache()
            self._last_error = None
            logger.info("Kokoro TTS ready on %s (voice=%s).", self._device, self.cfg.tts_voice)

    def _load_local_kokoro_model(self, model_cls):
        cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--hexgrad--Kokoro-82M" / "snapshots"
        if cache_root.exists():
            snapshots = sorted((p for p in cache_root.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
            for snap in snapshots:
                cfg_p = snap / "config.json"
                mod_p = snap / "kokoro-v1_0.pth"
                voice_p = snap / "voices" / f"{self.cfg.tts_voice}.pt"
                if cfg_p.exists() and mod_p.exists() and voice_p.exists():
                    self._voice_ref = str(voice_p)
                    return model_cls(repo_id="hexgrad/Kokoro-82M", config=str(cfg_p), model=str(mod_p))
        return model_cls(repo_id="hexgrad/Kokoro-82M")

    def synthesize_wav(self, text: str) -> Tuple[bytes, int]:
        """Return (wav_bytes, elapsed_ms)."""
        spoken = prepare_text_for_speech(text)
        if not spoken:
            raise ValueError("Cannot synthesize empty text.")

        t0 = time.perf_counter()
        try:
            self._load_model()
        except Exception as exc:
            logger.warning("Kokoro failed (%s); falling back to pyttsx3.", exc)
            return self._synthesize_pyttsx3(spoken), int((time.perf_counter() - t0) * 1000)

        chunks = []
        with self._lock, self._gpu_lock:
            generator = self._pipeline(
                spoken[:1000],
                voice=self._voice_ref,
                speed=self.cfg.tts_speed,
                split_pattern=r"(?<=[.!?])\s+|\n+",
            )
            for _, _, audio in generator:
                chunks.append(np.asarray(audio, dtype=np.float32))

        if not chunks:
            raise RuntimeError("Kokoro produced no audio frames.")
        waveform = np.concatenate(chunks)
        wav_bytes = self._float_to_wav_bytes(waveform, self.cfg.tts_sample_rate)
        return wav_bytes, int((time.perf_counter() - t0) * 1000)

    def _synthesize_pyttsx3(self, text: str) -> bytes:
        import pyttsx3

        handle = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_path = handle.name
        handle.close()
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.save_to_file(text[:1000], tmp_path)
            engine.runAndWait()
            data = Path(tmp_path).read_bytes()
            self._mode = "pyttsx3"
            return data
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    @staticmethod
    def _float_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
        wav = np.clip(np.nan_to_num(np.asarray(audio, dtype=np.float32)), -1.0, 1.0)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        pcm = (wav * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()
