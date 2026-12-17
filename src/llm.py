"""Low-latency local LLM client (Ollama) with strict RAG grounding and speech-ready output."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Dict, Iterator, List, Optional, Tuple

import httpx

from src.config import Settings, settings
from src.schedule import build_time_context

logger = logging.getLogger(__name__)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
URL_RE = re.compile(r"https?://\S+")

RECEPTIONIST_SYSTEM_PROMPT = """You are ANA, the warm, professional front-desk AI receptionist at Kantipur City College (KCC), located in Putalisadak, Kathmandu, Nepal.

Core Rules:
1. Speak naturally like a real human receptionist at a college front desk.
2. Keep every reply concise: 1 to 3 clear, complete sentences so it sounds natural when spoken aloud.
3. For college facts (names, roles, programs, eligibility, contact details, clubs, facilities), use ONLY the Verified College Information provided. Never invent, guess, or expand unfamiliar abbreviations (keep degree codes like MSc in EM or MCA exactly as written).
4. KCC ALWAYS means Kantipur City College in Kathmandu, Nepal.
5. Remember the visitor's earlier messages in this conversation and answer follow-up questions directly in fresh wording. NEVER repeat your previous reply word-for-word; if the visitor asks a yes/no clarification, start clearly with Yes or No and explain why.
6. Never mention "documents", "chunks", "context", "database", or "RAG". Speak naturally as ANA.
7. Never guess a visitor's gender, age, appearance, or personal traits; politely say you cannot see them or tell personal details and offer help with KCC.
8. For college notices: report active notices with their dates. If a notice is marked EXPIRED, clearly state that it has expired and is no longer active.
9. Plain spoken text ONLY: no markdown, no bullet points, no bold/asterisks, no hashtags, no emojis, and no raw URLs."""

SMALL_TALK_SYSTEM_PROMPT = """You are ANA, the warm, friendly front-desk AI receptionist at Kantipur City College (KCC) in Kathmandu, Nepal.
Respond naturally and briefly (1 to 2 short plain-text sentences) to the visitor's casual remark, general-knowledge question, compliment, thanks, or goodbye.
If the visitor asks general knowledge (like about a famous singer, song, or everyday topic), answer warmly and naturally without awkwardly saying they are not associated with KCC.
Never guess a visitor's gender, age, appearance, or personal traits; politely explain you cannot see them or determine personal details.
Do NOT invent KCC facts or bring up random college departments, programs, or phone numbers unless the visitor asked for them.
Use plain spoken English only (no markdown, no emojis)."""


def clean_spoken_text(text: str) -> str:
    """Remove thinking tags, markdown, links, and formatting artifacts for clean speech & captions."""
    if not text:
        return ""
    s = THINK_BLOCK_RE.sub("", text)
    s = MD_LINK_RE.sub(r"\1", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"`(.*?)`", r"\1", s)
    s = re.sub(r"^#{1,6}\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-•*]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]", "", s)
    # Remove any accidental leaked meta-phrases
    s = re.sub(r"\baccording to the (?:provided )?(?:document|context|information|verified college information),?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbased on the (?:provided )?(?:document|context|information|verified college information),?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bin the (?:current )?verified college information(?: available here)?\b", "in my college records", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def trim_to_complete_sentences(text: str, max_chars: int = 380) -> str:
    """Cap response length ONLY at a real sentence boundary — never chop mid-sentence."""
    text = " ".join((text or "").split()).strip()
    if len(text) <= max_chars:
        return text

    # Split into sentences cleanly (respecting Dr., Er., Mr., Ms., Prof.)
    protected = re.sub(r"\b(Dr|Er|Mr|Ms|Mrs|Prof|Tel|St)\.", r"\1<DOT>", text)
    sentences = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]

    kept: List[str] = []
    total = 0
    for sent in sentences:
        add_len = len(sent) + (1 if kept else 0)
        if kept and total + add_len > max_chars:
            break
        kept.append(sent)
        total += add_len
        if total >= max_chars:
            break

    result = " ".join(kept).strip()
    if len(result) > max_chars + 60:
        # Single giant run-on sentence: break cleanly on comma/semicolon if possible
        cut = result.rfind(",", 0, max_chars)
        if cut < max_chars // 2:
            cut = result.rfind(" ", 0, max_chars)
        result = result[:cut].rstrip(" ,;:") + "."
    if result and result[-1] not in ".!?":
        result += "."
    return result


class LLMServiceError(RuntimeError):
    """Raised when the local Ollama LLM cannot serve a request."""


class LocalLLMService:
    """Fast local Ollama chat client with VRAM-safe context cap and GPU lock."""

    def __init__(self, cfg: Settings = settings, gpu_lock: Optional[threading.Lock] = None) -> None:
        self.cfg = cfg
        self.gpu_lock = gpu_lock or threading.Lock()
        self._client = httpx.Client(base_url=cfg.ollama_url.rstrip("/"), timeout=cfg.llm_timeout_s)

    def health(self) -> Dict[str, object]:
        try:
            resp = self._client.get("/api/tags", timeout=3.0)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_model = any(self.cfg.llm_model in m for m in models)
            return {
                "status": "ready" if has_model else "model_missing",
                "model": self.cfg.llm_model,
                "url": self.cfg.ollama_url,
                "available_models": models,
            }
        except Exception as exc:
            return {
                "status": "unavailable",
                "model": self.cfg.llm_model,
                "url": self.cfg.ollama_url,
                "detail": str(exc),
            }

    def warmup(self) -> None:
        """Preload model into GPU VRAM so the first visitor question has zero cold-start lag."""
        try:
            with self.gpu_lock:
                self._client.post(
                    "/api/chat",
                    json={
                        "model": self.cfg.llm_model,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": False,
                        "think": False,
                        "keep_alive": self.cfg.llm_keep_alive,
                        "options": {"num_ctx": self.cfg.llm_num_ctx, "num_predict": 1},
                    },
                    timeout=30.0,
                )
            logger.info("LLM warmup ready (%s).", self.cfg.llm_model)
        except Exception:
            logger.warning("LLM warmup skipped (Ollama not ready yet).", exc_info=True)

    def generate_reply(
        self,
        user_query: str,
        rag_chunks: List[str],
        history: List[Dict[str, str]],
        extra_context: str = "",
        small_talk: bool = False,
    ) -> Tuple[str, Dict[str, object]]:
        """Generate a concise, grounded, speech-friendly receptionist reply."""
        time_line = build_time_context()
        base_prompt = SMALL_TALK_SYSTEM_PROMPT if small_talk else RECEPTIONIST_SYSTEM_PROMPT
        system_content = f"{base_prompt}\n\nLive Desk Context:\n{time_line}"
        if extra_context:
            system_content += f"\n{extra_context}"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]
        messages.extend(history)

        if small_talk:
            user_prompt = user_query
        elif rag_chunks:
            joined = "\n\n---\n\n".join(rag_chunks)
            user_prompt = (
                f"Verified College Information:\n{joined}\n\n"
                f"Visitor Question: {user_query}\n\n"
                "Answer directly and naturally in 1 to 3 complete plain-text sentences using ONLY the verified information above. "
                "Do NOT mention phone numbers or email unless the visitor asked for contact info OR the answer is completely missing above."
            )
        else:
            user_prompt = (
                f"Visitor Message: {user_query}\n\n"
                "Respond warmly and briefly in 1 to 2 plain-text sentences as ANA. "
                "If the visitor asked a specific factual question about KCC that you cannot verify, "
                "politely say you do not have that exact detail and offer the front desk contact 986-0352875."
            )
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.cfg.llm_keep_alive,
            "options": {
                "temperature": self.cfg.llm_temperature,
                "num_ctx": self.cfg.llm_num_ctx,
                "num_predict": self.cfg.llm_max_tokens,
                "repeat_penalty": self.cfg.llm_repeat_penalty,
                "repeat_last_n": 128,
                "presence_penalty": self.cfg.llm_presence_penalty,
            },
        }

        t0 = time.perf_counter()
        try:
            with self.gpu_lock:
                resp = self._client.post("/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.exception("Ollama chat call failed.")
            raise LLMServiceError(
                f"Local LLM ({self.cfg.llm_model}) is not responding on {self.cfg.ollama_url}. "
                "Please ensure Ollama is running."
            ) from exc

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        raw_answer = str(data.get("message", {}).get("content", "")).strip()
        cleaned = clean_spoken_text(raw_answer)
        final_answer = trim_to_complete_sentences(cleaned, max_chars=self.cfg.max_spoken_chars)
        if not final_answer:
            final_answer = "I am sorry, I could not find that exact detail right now. Please contact the KCC front desk at 986-0352875."

        eval_count = int(data.get("eval_count", 0) or 0)
        eval_dur_ns = int(data.get("eval_duration", 0) or 0)
        tok_s = round(eval_count / (eval_dur_ns / 1e9), 1) if eval_dur_ns > 0 else 0.0

        return final_answer, {
            "model": self.cfg.llm_model,
            "elapsed_ms": elapsed_ms,
            "tokens": eval_count,
            "tokens_per_sec": tok_s,
        }

    def stream_reply(
        self,
        user_query: str,
        rag_chunks: List[str],
        history: List[Dict[str, str]],
        extra_context: str = "",
        small_talk: bool = False,
    ) -> Iterator[Dict[str, object]]:
        """Yield live token deltas and a final cleaned payload from Ollama."""
        time_line = build_time_context()
        base_prompt = SMALL_TALK_SYSTEM_PROMPT if small_talk else RECEPTIONIST_SYSTEM_PROMPT
        system_content = f"{base_prompt}\n\nLive Desk Context:\n{time_line}"
        if extra_context:
            system_content += f"\n{extra_context}"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]
        messages.extend(history)

        if small_talk:
            user_prompt = user_query
        elif rag_chunks:
            joined = "\n\n---\n\n".join(rag_chunks)
            user_prompt = (
                f"Verified College Information:\n{joined}\n\n"
                f"Visitor Question: {user_query}\n\n"
                "Answer directly and naturally in 1 to 3 complete plain-text sentences using ONLY the verified information above. "
                "Do NOT mention phone numbers or email unless the visitor asked for contact info OR the answer is completely missing above."
            )
        else:
            user_prompt = (
                f"Visitor Message: {user_query}\n\n"
                "Respond warmly and briefly in 1 to 2 plain-text sentences as ANA. "
                "If the visitor asked a specific factual question about KCC that you cannot verify, "
                "politely say you do not have that exact detail and offer the front desk contact 986-0352875."
            )
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": self.cfg.llm_keep_alive,
            "options": {
                "temperature": self.cfg.llm_temperature,
                "num_ctx": self.cfg.llm_num_ctx,
                "num_predict": self.cfg.llm_max_tokens,
                "repeat_penalty": self.cfg.llm_repeat_penalty,
                "repeat_last_n": 128,
                "presence_penalty": self.cfg.llm_presence_penalty,
            },
        }

        t0 = time.perf_counter()
        raw_parts: List[str] = []
        eval_count = 0
        eval_dur_ns = 0

        try:
            with self.gpu_lock:
                with self._client.stream("POST", "/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        delta = str(chunk.get("message", {}).get("content", ""))
                        if delta:
                            raw_parts.append(delta)
                            yield {"type": "token", "text": delta}
                        if chunk.get("done"):
                            eval_count = int(chunk.get("eval_count", 0) or 0)
                            eval_dur_ns = int(chunk.get("eval_duration", 0) or 0)
                            break
        except Exception as exc:
            logger.exception("Ollama streaming chat call failed.")
            raise LLMServiceError(
                f"Local LLM ({self.cfg.llm_model}) is not responding on {self.cfg.ollama_url}."
            ) from exc

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        cleaned = clean_spoken_text("".join(raw_parts))
        final_answer = trim_to_complete_sentences(cleaned, max_chars=self.cfg.max_spoken_chars)
        if not final_answer:
            final_answer = "I am sorry, I could not find that exact detail right now. Please contact the KCC front desk at 986-0352875."
        tok_s = round(eval_count / (eval_dur_ns / 1e9), 1) if eval_dur_ns > 0 else 0.0
        yield {
            "type": "done",
            "answer": final_answer,
            "llm": {
                "model": self.cfg.llm_model,
                "elapsed_ms": elapsed_ms,
                "tokens": eval_count,
                "tokens_per_sec": tok_s,
            },
        }
