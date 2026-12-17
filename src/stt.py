"""Speech-to-Text service (Faster-Whisper int8 on CPU) with Nepali hotwords & phonetic repair."""

from __future__ import annotations

import logging
import os
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Optional

from src.config import Settings, settings
from src.lexicon import NepaliLexicon

logger = logging.getLogger(__name__)

NOISE_FILLERS = {"uh", "um", "hmm", "mmm", "with", "the", "and", "again", "you", "thank you."}
KNOWN_WHISPER_HALLUCINATIONS = {
    "thank you for watching",
    "thanks for watching",
    "subscribe to my channel",
    "subtitles by",
    "and join the men again",
    "it feels like it's a creeper",
    "it feels like its a creeper",
}


class SpeechToTextService:
    """CPU int8 Faster-Whisper STT with KCC initial prompt, hotwords, and Nepali phonetic repair."""

    def __init__(
        self,
        cfg: Settings = settings,
        lexicon: Optional[NepaliLexicon] = None,
        model_dir: Optional[Path] = None,
        gpu_lock: Optional[threading.Lock] = None,
    ) -> None:
        self.cfg = cfg
        self.lexicon = lexicon or NepaliLexicon.from_data_dir(cfg.data_dir)
        self.model_dir = Path(model_dir) if model_dir else cfg.active_stt_dir
        self._model = None
        self._lock = threading.Lock()
        self._gpu_lock = gpu_lock or threading.Lock()
        self._active_device = cfg.stt_device
        self._active_compute = cfg.stt_compute_type
        self._initial_prompt = self.lexicon.build_whisper_initial_prompt()
        # large-v3-turbo can loop/repeat when given aggressive hotwords; use initial_prompt + Nepali phonetic repair instead
        self._hotwords = None if "turbo" in self.model_dir.name.lower() else self.lexicon.build_whisper_hotwords()

    def status(self) -> Dict[str, object]:
        return {
            "status": "ready" if self._model is not None else "lazy",
            "model": self.model_dir.name,
            "path": str(self.model_dir),
            "device": self._active_device,
            "compute_type": self._active_compute,
            "cpu_threads": self.cfg.stt_cpu_threads,
        }

    def preload(self) -> None:
        self._load_model()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.model_dir.exists():
                raise FileNotFoundError(f"STT model directory missing: {self.model_dir}")
            from faster_whisper import WhisperModel

            t0 = time.perf_counter()
            attempts = (
                [(self.cfg.stt_device, self.cfg.stt_compute_type), ("cpu", "int8")]
                if self.cfg.stt_device != "cpu"
                else [("cpu", "int8")]
            )
            last_err = None
            for dev, ctype in attempts:
                try:
                    logger.info("Loading Faster-Whisper (%s) on %s/%s...", self.model_dir.name, dev, ctype)
                    self._model = WhisperModel(
                        str(self.model_dir),
                        device=dev,
                        compute_type=ctype,
                        cpu_threads=self.cfg.stt_cpu_threads,
                    )
                    self._active_device = dev
                    self._active_compute = ctype
                    logger.info(
                        "Faster-Whisper (%s) ready on %s/%s in %dms.",
                        self.model_dir.name,
                        dev,
                        ctype,
                        int((time.perf_counter() - t0) * 1000),
                    )
                    return
                except Exception as exc:
                    last_err = exc
                    logger.warning("Faster-Whisper load failed on %s/%s: %s", dev, ctype, exc)
            raise RuntimeError(f"Could not load Faster-Whisper: {last_err}")

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".webm") -> Dict[str, object]:
        if not audio_bytes:
            raise ValueError("Empty audio received.")
        self._load_model()

        suffix = suffix if suffix.startswith(".") else f".{suffix}"
        tmp_path: Optional[str] = None
        t0 = time.perf_counter()
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(audio_bytes)
                tmp_path = f.name

            with self._lock, self._gpu_lock:
                # Only enable Silero VAD on longer clips (>1.5s); short utterances like "Hi" can get clipped by VAD
                use_vad = len(audio_bytes) > 48_000
                segments_gen, info = self._model.transcribe(
                    tmp_path,
                    language="en",
                    beam_size=self.cfg.stt_beam_size,
                    repetition_penalty=1.15,
                    no_repeat_ngram_size=3,
                    compression_ratio_threshold=2.2,
                    log_prob_threshold=-1.0,
                    no_speech_threshold=0.65,
                    vad_filter=use_vad,
                    vad_parameters={"min_silence_duration_ms": 250, "speech_pad_ms": 250} if use_vad else None,
                    condition_on_previous_text=False,
                    initial_prompt=self._initial_prompt,
                    hotwords=self._hotwords,
                )
                segments = list(segments_gen)

            raw_text = " ".join(seg.text.strip() for seg in segments).strip()
            avg_logprob = statistics.mean([float(getattr(s, "avg_logprob", 0.0) or 0.0) for s in segments]) if segments else 0.0
            no_speech_prob = max([float(getattr(s, "no_speech_prob", 0.0) or 0.0) for s in segments]) if segments else 0.0
            compression_ratio = max([float(getattr(s, "compression_ratio", 0.0) or 0.0) for s in segments]) if segments else 0.0

            cleaned, fixes = self._postprocess(
                raw_text,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                compression_ratio=compression_ratio,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            return {
                "text": cleaned,
                "raw_text": raw_text,
                "fixes": fixes,
                "duration": round(float(info.duration or 0.0), 2),
                "elapsed_ms": elapsed_ms,
                "model": self.model_dir.name,
                "avg_logprob": round(avg_logprob, 3),
                "no_speech_prob": round(no_speech_prob, 3),
            }
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _postprocess(
        self,
        raw_text: str,
        avg_logprob: float,
        no_speech_prob: float,
        compression_ratio: float = 0.0,
    ) -> tuple[str, list[str]]:
        if not raw_text:
            return "", []
        if compression_ratio >= 2.4:
            logger.info("Rejected repetitive Whisper hallucination (compression_ratio=%.2f): %r", compression_ratio, raw_text[:80])
            return "", ["repetition_loop_rejected"]
        low = raw_text.strip(" .,!?:;\"'").lower()
        if low in NOISE_FILLERS or any(h in low for h in KNOWN_WHISPER_HALLUCINATIONS):
            return "", ["noise_rejected"]

        repaired, fixes = self.lexicon.repair_transcript(raw_text)
        rep_low = repaired.strip(" .,!?:;\"'").lower()

        # Reject very weak 1-2 word background-noise hallucinations unless they are greetings or KCC terms/people
        weak = no_speech_prob >= 0.68 or avg_logprob <= -1.05
        protected = bool(self.lexicon.find_mentioned_people(repaired)) or any(
            k in rep_low
            for k in (
                "hi", "hello", "hey", "namaste", "bye", "thanks", "thank", "yes", "no", "okay", "ok",
                "kcc", "bca", "bit", "bba", "bbs", "basw", "ravi", "raju", "fee", "admission", "schedule", "time",
            )
        )
        if weak and not protected and len(rep_low.split()) <= 2:
            return "", ["weak_audio_rejected"]

        return repaired, fixes
