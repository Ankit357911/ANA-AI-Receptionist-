# ANA — AI Front-Desk Receptionist (Kantipur City College)

A low-latency, local, offline-capable AI college receptionist with voice recognition, Nepali name repair, Hybrid RAG (BM25 + FAISS), conversation memory, live Kathmandu time & teacher schedule awareness, Kokoro neural TTS, and fast in-memory Wav2Lip lip-sync video generation.

## Hardware Budget (RTX 3050 6 GB Laptop + 16 GB RAM)
- **GPU (~4.0 GB peak / 6 GB VRAM):** Local Ollama LLM (`num_ctx=4096`, thinking disabled) + in-memory Wav2Lip (FP16 autocast + pre-cached avatar face box), coordinated by a shared GPU lock.
- **CPU (0 GB VRAM):** Faster-Whisper (`int8`), Kokoro-82M TTS, Hybrid RAG (`BM25 + all-MiniLM-L6-v2 + FAISS`), and FastAPI.

## Quick Start
```powershell
.\start_ana.ps1
```
Then open **http://127.0.0.1:8020** in your browser.

## Project Layout
- `main.py` — server entrypoint
- `start_ana.ps1` — one-click launcher (starts Ollama + ANA)
- `src/config.py` — centralized settings and hardware budgets
- `src/lexicon.py` — auto-extracted Nepali name lexicon + phonetic/fuzzy repair
- `src/rag.py` — unified Hybrid RAG (BM25 with Nepali phonetic tokens + FAISS dense + RRF)
- `src/schedule.py` — Kathmandu live clock, time-aware greetings, teacher schedule lookup
- `src/memory.py` — sliding-window conversation memory + rolling summary + follow-up expansion
- `src/llm.py` — Ollama chat client with strict anti-hallucination receptionist prompt
- `src/stt.py` — Faster-Whisper (`int8` CPU) with KCC hotwords & Nepali phonetic repair
- `src/tts.py` — Kokoro-82M TTS with academic/Nepali pronunciation normalization
- `src/avatar.py` — fast in-memory Wav2Lip renderer with cached face box + direct ffmpeg piping
- `src/cache.py` — safe response cache (never caches refusals, errors, greetings, or schedules)
- `src/receptionist.py` — core receptionist orchestrator
- `src/server.py` — FastAPI backend
- `frontend/` — front-desk kiosk web UI
- `data/` — Kantipur City College knowledge base files
- `assets/avatar/nepali_receptionist_neutral.png` — ANA receptionist portrait
