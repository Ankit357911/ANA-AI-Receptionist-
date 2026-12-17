"""Centralized configuration and hardware resource budgets for ANA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    storage_dir: Path = BASE_DIR / "storage"
    rag_index_dir: Path = BASE_DIR / "storage" / "rag_index"
    notices_path: Path = BASE_DIR / "storage" / "notices.json"
    cache_dir: Path = BASE_DIR / "cache"
    response_cache_path: Path = BASE_DIR / "cache" / "responses.json"
    wav2lip_cache_dir: Path = BASE_DIR / "cache" / "wav2lip"
    face_box_cache_path: Path = BASE_DIR / "storage" / "avatar_face_box.json"
    avatar_path: Path = BASE_DIR / "assets" / "avatar" / "nepali_receptionist_neutral.png"
    wav2lip_dir: Path = BASE_DIR / "Wav2Lip"
    wav2lip_checkpoint: Path = BASE_DIR / "Wav2Lip" / "checkpoints" / "wav2lip_gan.pth"
    embed_model_dir: Path = BASE_DIR / "models" / "embedding_model"
    stt_turbo_dir: Path = BASE_DIR / "models" / "stt" / "faster-whisper-large-v3-turbo"
    stt_small_dir: Path = BASE_DIR / "models" / "stt" / "faster-whisper-small"
    frontend_dir: Path = BASE_DIR / "frontend"

    # Institution & time awareness
    institution_name: str = "Kantipur City College (KCC)"
    institution_short: str = "KCC"
    institution_location: str = "Putalisadak, Kathmandu, Nepal"
    timezone: str = "Asia/Kathmandu"

    # LLM (Ollama on RTX 3050 6 GB GPU — capped context for tight VRAM budget)
    ollama_url: str = os.getenv("ANA_OLLAMA_URL", "http://127.0.0.1:11434")
    llm_model: str = os.getenv("ANA_LLM_MODEL", "qwen2.5:3b")
    llm_num_ctx: int = int(os.getenv("ANA_LLM_NUM_CTX", "4096"))
    llm_max_tokens: int = int(os.getenv("ANA_LLM_MAX_TOKENS", "120"))
    llm_temperature: float = float(os.getenv("ANA_LLM_TEMPERATURE", "0.28"))
    llm_repeat_penalty: float = float(os.getenv("ANA_LLM_REPEAT_PENALTY", "1.15"))
    llm_presence_penalty: float = float(os.getenv("ANA_LLM_PRESENCE_PENALTY", "0.0"))
    llm_keep_alive: str = os.getenv("ANA_LLM_KEEP_ALIVE", "30m")
    llm_timeout_s: float = float(os.getenv("ANA_LLM_TIMEOUT", "45"))

    # Conversation memory window (6 full turns verbatim + rolling summary inside 4K ctx)
    max_history_messages: int = int(os.getenv("ANA_MAX_HISTORY_MESSAGES", "12"))
    max_summary_chars: int = int(os.getenv("ANA_MAX_SUMMARY_CHARS", "700"))

    # STT (CUDA int8_float16 — ~760ms turbo / ~540ms small; auto-falls back to CPU int8)
    stt_variant: str = os.getenv("ANA_STT_VARIANT", "turbo")
    stt_device: str = os.getenv("ANA_STT_DEVICE", "cuda")
    stt_compute_type: str = os.getenv("ANA_STT_COMPUTE_TYPE", "int8_float16")
    stt_cpu_threads: int = int(os.getenv("ANA_STT_CPU_THREADS", "6"))
    stt_beam_size: int = int(os.getenv("ANA_STT_BEAM_SIZE", "2"))

    # TTS (Kokoro-82M on CUDA — ~250ms, ~320 MB VRAM; auto-falls back to CPU)
    tts_voice: str = os.getenv("ANA_TTS_VOICE", "af_heart")
    tts_lang_code: str = os.getenv("ANA_TTS_LANG", "a")
    tts_speed: float = float(os.getenv("ANA_TTS_SPEED", "1.08"))
    tts_sample_rate: int = 24000
    tts_device: str = os.getenv("ANA_TTS_DEVICE", "cuda")

    # Embeddings & Hybrid RAG (CUDA — ~8ms, ~150 MB VRAM; auto-falls back to CPU)
    embed_device: str = os.getenv("ANA_EMBED_DEVICE", "cuda")
    rag_chunk_size: int = 580
    rag_chunk_overlap: int = 90
    rag_top_k: int = 5

    # Offline OCR for temporary notices & small PDFs (CPU ONNX — 0 MB GPU VRAM)
    ocr_max_pages: int = int(os.getenv("ANA_OCR_MAX_PAGES", "3"))
    ocr_en_rec_model: Path = BASE_DIR / "models" / "ocr" / "PP-OCRv3" / "en_PP-OCRv3_rec_infer.onnx"

    # Wav2Lip (In-memory GPU inference with cached face box — ~1.0 GB VRAM)
    wav2lip_fps: int = int(os.getenv("ANA_WAV2LIP_FPS", "18"))
    wav2lip_batch_size: int = int(os.getenv("ANA_WAV2LIP_BATCH_SIZE", "32"))
    wav2lip_max_width: int = int(os.getenv("ANA_WAV2LIP_MAX_WIDTH", "640"))
    wav2lip_pads: tuple[int, int, int, int] = (0, 20, 0, 0)
    wav2lip_device: str = os.getenv("ANA_WAV2LIP_DEVICE", "cuda")

    # Reply length budget (keeps TTS + Wav2Lip fast and natural at front desk)
    max_spoken_chars: int = int(os.getenv("ANA_MAX_SPOKEN_CHARS", "300"))

    # Server
    host: str = os.getenv("ANA_HOST", "127.0.0.1")
    port: int = int(os.getenv("ANA_PORT", "8020"))
    preload_on_startup: bool = os.getenv("ANA_PRELOAD", "1").strip().lower() not in {"0", "false", "no"}

    @property
    def active_stt_dir(self) -> Path:
        variant = self.stt_variant.strip().lower()
        if variant == "small":
            return self.stt_small_dir
        if variant in {"turbo", "auto"} and self.stt_turbo_dir.exists() and (self.stt_turbo_dir / "model.bin").exists():
            return self.stt_turbo_dir
        return self.stt_small_dir


settings = Settings()
