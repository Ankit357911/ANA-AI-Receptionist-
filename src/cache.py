"""Safe response cache that never traps errors, refusals, greetings, or time-sensitive answers."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from src.config import Settings, settings

logger = logging.getLogger(__name__)

# Phrases indicating refusal/uncertainty — NEVER cache these!
DO_NOT_CACHE_ANSWER_PHRASES = (
    "i don't know",
    "i do not know",
    "i do not have",
    "i don't have",
    "do not have",
    "don't have",
    "on hand",
    "not listed",
    "not mentioned",
    "could not find",
    "cannot answer",
    "not responding",
    "error",
    "sorry, i could not",
)


def normalize_cache_key(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"\bb\s*c\s*a\s*[- ]?\s*i\s*t\b", "bca-it", s)
    s = re.sub(r"[^a-z0-9\-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class SafeResponseCache:
    def __init__(self, path: Optional[Path] = None, cfg: Settings = settings) -> None:
        self.path = path or cfg.response_cache_path
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, str]] = self._load()

    def _load(self) -> Dict[str, Dict[str, str]]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            logger.warning("Could not parse response cache; starting fresh.", exc_info=True)
            return {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def is_eligible_query(query: str, is_follow_up: bool = False) -> bool:
        if is_follow_up:
            return False
        key = normalize_cache_key(query)
        if len(key.split()) < 2:
            return False
        # Time-sensitive and temporary notice questions must always compute fresh
        if re.search(
            r"\b(now|right now|today|time|schedule|routine|currently|morning|afternoon|evening|"
            r"notice|notices|announcement|announcements|circular|circulars|expired|latest|upcoming)\b",
            key,
        ):
            return False
        return True

    @staticmethod
    def is_safe_answer(answer: str) -> bool:
        low = (answer or "").lower().strip()
        if len(low) < 15:
            return False
        return not any(p in low for p in DO_NOT_CACHE_ANSWER_PHRASES)

    def get(self, query: str, is_follow_up: bool = False) -> Optional[str]:
        if not self.is_eligible_query(query, is_follow_up=is_follow_up):
            return None
        key = normalize_cache_key(query)
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            ans = str(entry.get("answer", "")).strip()
            return ans if self.is_safe_answer(ans) else None

    def put(self, query: str, answer: str, is_follow_up: bool = False) -> None:
        if not self.is_eligible_query(query, is_follow_up=is_follow_up):
            return
        if not self.is_safe_answer(answer):
            return
        key = normalize_cache_key(query)
        with self._lock:
            self._data[key] = {
                "answer": answer.strip(),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._save()

    def count(self) -> int:
        with self._lock:
            return len(self._data)
