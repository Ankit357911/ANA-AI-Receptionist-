"""FastAPI web server for ANA AI Receptionist."""

from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import settings
from src.llm import LLMServiceError
from src.receptionist import ReceptionistEngine
from src.schedule import get_kathmandu_now, time_of_day_period

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

engine = ReceptionistEngine(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.frontend_dir.mkdir(parents=True, exist_ok=True)
    engine.avatar.media_dir.mkdir(parents=True, exist_ok=True)
    if settings.preload_on_startup:
        engine.warmup_background()
    yield


app = FastAPI(title="ANA — Kantipur City College AI Receptionist", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings.frontend_dir.mkdir(parents=True, exist_ok=True)
engine.avatar.media_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=settings.frontend_dir), name="static")
app.mount("/media/wav2lip", StaticFiles(directory=engine.avatar.media_dir), name="wav2lip-media")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1500)
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    meta: Dict[str, object]


class RenderRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class SessionResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class NoticeCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    text: str = Field(..., min_length=1, max_length=25000)
    active_from: Optional[str] = None
    expires_at: Optional[str] = None
    source_filename: str = ""


class NoticeUpdateRequest(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=160)
    text: Optional[str] = Field(None, min_length=1, max_length=25000)
    active_from: Optional[str] = None
    expires_at: Optional[str] = None


class NoticeExtendRequest(BaseModel):
    days: int = Field(7, ge=1, le=365)


class KnowledgeSaveRequest(BaseModel):
    content: str = Field(..., max_length=300000)


SAFE_KNOWLEDGE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9 _\-().]{0,100}$")


def _resolve_knowledge_path(filename: str, allow_auto_txt: bool = False) -> Path:
    raw = (filename or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if allow_auto_txt and "." not in raw:
        raw = f"{raw}.txt"
    if not SAFE_KNOWLEDGE_NAME_RE.match(raw):
        raise HTTPException(status_code=400, detail="Filename contains unsupported characters.")
    if Path(raw).suffix.lower() not in {".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Only .txt and .md knowledge files are supported.")
    data_root = settings.data_dir.resolve()
    resolved = (data_root / raw).resolve()
    if resolved.parent != data_root:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return resolved


@app.get("/")
def index() -> FileResponse:
    return FileResponse(settings.frontend_dir / "index.html")


@app.get("/assets/avatar/neutral")
def neutral_avatar() -> FileResponse:
    if not settings.avatar_path.exists():
        raise HTTPException(status_code=404, detail="Avatar image not found.")
    return FileResponse(settings.avatar_path)


@app.get("/assets/ui/{filename}")
def ui_asset(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid asset name.")
    ui_dir = (settings.base_dir / "assets" / "ui").resolve()
    target = (ui_dir / filename).resolve()
    if target.parent != ui_dir or not target.exists():
        raise HTTPException(status_code=404, detail="UI asset not found.")
    return FileResponse(target)


@app.get("/api/status")
def status() -> Dict[str, object]:
    now = get_kathmandu_now(settings)
    info = engine.status()
    info["clock"] = {
        "timezone": settings.timezone,
        "date": now.strftime("%A, %b %d, %Y"),
        "time": now.strftime("%I:%M %p").lstrip("0"),
        "period": time_of_day_period(now),
    }
    return info


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    session_id = payload.session_id or uuid4().hex
    try:
        answer, meta = engine.answer_text(payload.message, session_id=session_id)
        return ChatResponse(session_id=session_id, answer=answer, meta=meta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat endpoint failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    session_id = payload.session_id or uuid4().hex

    def _event_gen():
        try:
            for item in engine.stream_answer_events(payload.message, session_id=session_id):
                ev = item.get("event", "message")
                yield f"event: {ev}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.exception("Streaming chat failed.")
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/avatar/render")
def render_avatar(payload: RenderRequest) -> Dict[str, object]:
    try:
        return engine.render_avatar_video(payload.text)
    except Exception as exc:
        logger.exception("Avatar rendering failed.")
        raise HTTPException(status_code=500, detail=f"Avatar rendering failed: {exc}") from exc


@app.post("/api/tts")
def tts(payload: RenderRequest) -> Response:
    try:
        wav_bytes, elapsed_ms = engine.synthesize_audio_only(payload.text)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"X-TTS-Elapsed-Ms": str(elapsed_ms)},
        )
    except Exception as exc:
        logger.exception("TTS failed.")
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> Dict[str, object]:
    try:
        audio_bytes = await audio.read()
        suffix = Path(audio.filename or "voice.webm").suffix or ".webm"
        result = engine.transcribe_audio(audio_bytes, suffix=suffix)
        if not result.get("text"):
            raise HTTPException(status_code=422, detail="Could not hear a clear question. Please speak again.")
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Transcription failed.")
        raise HTTPException(status_code=500, detail=f"Speech recognition failed: {exc}") from exc


@app.post("/api/session/reset")
def reset_session(payload: SessionResetRequest) -> Dict[str, str]:
    engine.reset_session(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id}


@app.post("/api/rag/reindex")
def reindex() -> Dict[str, object]:
    return engine.reload_knowledge()


# ==================== Offline OCR & Time-Aware Notice APIs ====================

@app.post("/api/notices/extract")
async def extract_notice_document(file: UploadFile = File(...)) -> Dict[str, object]:
    try:
        raw_bytes = await file.read()
        return engine.ocr.extract_document(raw_bytes, filename=file.filename or "notice.png")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("OCR extraction failed.")
        raise HTTPException(status_code=500, detail=f"OCR extraction failed: {exc}") from exc


@app.get("/api/notices")
def list_notices(status: Optional[str] = None) -> Dict[str, object]:
    today = get_kathmandu_now(settings).date()
    return {
        "today": today.isoformat(),
        "counts": engine.notices.counts(today),
        "notices": engine.notices.list_notices(status=status, today=today),
    }


@app.post("/api/notices")
def create_notice(payload: NoticeCreateRequest) -> Dict[str, object]:
    try:
        today = get_kathmandu_now(settings).date()
        notice = engine.notices.create_notice(
            title=payload.title,
            text=payload.text,
            active_from=payload.active_from,
            expires_at=payload.expires_at,
            source_filename=payload.source_filename,
            today=today,
        )
        rag_info = engine.reload_knowledge()
        return {
            "notice": notice.to_public_dict(today),
            "counts": engine.notices.counts(today),
            "rag": rag_info,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Creating notice failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/api/notices/{notice_id}")
def update_notice(notice_id: str, payload: NoticeUpdateRequest) -> Dict[str, object]:
    try:
        today = get_kathmandu_now(settings).date()
        notice = engine.notices.update_notice(
            notice_id=notice_id,
            title=payload.title,
            text=payload.text,
            active_from=payload.active_from,
            expires_at=payload.expires_at,
        )
        rag_info = engine.reload_knowledge()
        return {
            "notice": notice.to_public_dict(today),
            "counts": engine.notices.counts(today),
            "rag": rag_info,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Updating notice failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/notices/{notice_id}/expire")
def expire_notice_now(notice_id: str) -> Dict[str, object]:
    try:
        today = get_kathmandu_now(settings).date()
        notice = engine.notices.expire_now(notice_id, today=today)
        rag_info = engine.reload_knowledge()
        return {
            "notice": notice.to_public_dict(today),
            "counts": engine.notices.counts(today),
            "rag": rag_info,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/notices/{notice_id}/extend")
def extend_notice(notice_id: str, payload: Optional[NoticeExtendRequest] = None) -> Dict[str, object]:
    try:
        today = get_kathmandu_now(settings).date()
        days = payload.days if payload else 7
        notice = engine.notices.extend_notice(notice_id, days=days, today=today)
        rag_info = engine.reload_knowledge()
        return {
            "notice": notice.to_public_dict(today),
            "counts": engine.notices.counts(today),
            "rag": rag_info,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/notices/{notice_id}")
def delete_notice(notice_id: str) -> Dict[str, object]:
    if not engine.notices.delete_notice(notice_id):
        raise HTTPException(status_code=404, detail=f"Notice '{notice_id}' not found.")
    today = get_kathmandu_now(settings).date()
    rag_info = engine.reload_knowledge()
    return {
        "status": "deleted",
        "id": notice_id,
        "counts": engine.notices.counts(today),
        "rag": rag_info,
    }


# ==================== College Knowledge File Manager APIs ====================

@app.get("/api/knowledge")
def list_knowledge_files() -> Dict[str, object]:
    files: List[Dict[str, object]] = []
    if settings.data_dir.exists():
        for path in sorted(settings.data_dir.glob("*"), key=lambda p: p.name.lower()):
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
                continue
            stat = path.stat()
            content = path.read_text(encoding="utf-8", errors="ignore")
            preview = " ".join(content.split())[:140]
            files.append(
                {
                    "name": path.name,
                    "size_bytes": stat.st_size,
                    "lines": len(content.splitlines()),
                    "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                    "preview": preview,
                }
            )
    return {"files": files, "count": len(files)}


@app.get("/api/knowledge/{filename}")
def read_knowledge_file(filename: str) -> Dict[str, object]:
    path = _resolve_knowledge_path(filename, allow_auto_txt=False)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Knowledge file '{filename}' not found.")
    stat = path.stat()
    return {
        "name": path.name,
        "content": path.read_text(encoding="utf-8", errors="ignore"),
        "size_bytes": stat.st_size,
        "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


@app.put("/api/knowledge/{filename}")
def save_knowledge_file(filename: str, payload: KnowledgeSaveRequest) -> Dict[str, object]:
    path = _resolve_knowledge_path(filename, allow_auto_txt=True)
    text = payload.content.replace("\r\n", "\n")
    if not text.strip():
        raise HTTPException(status_code=400, detail="File content cannot be empty.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    rag_info = engine.reload_knowledge()
    stat = path.stat()
    return {
        "status": "saved",
        "name": path.name,
        "size_bytes": stat.st_size,
        "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "rag": rag_info,
    }


@app.delete("/api/knowledge/{filename}")
def delete_knowledge_file(filename: str) -> Dict[str, object]:
    path = _resolve_knowledge_path(filename, allow_auto_txt=False)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Knowledge file '{filename}' not found.")
    path.unlink()
    rag_info = engine.reload_knowledge()
    return {
        "status": "deleted",
        "name": path.name,
        "rag": rag_info,
    }
