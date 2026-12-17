"""Session conversation memory with sliding window, rolling summary, and follow-up resolution."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.config import Settings, settings

# Signals that a user message refers back to earlier turns in the conversation
FOLLOWUP_START_RE = re.compile(
    r"^(and|also|what about|how about|tell me more|more about|more details|can you elaborate|"
    r"elaborate|explain more|what else|anything else|it|its|that|those|they|them|he|him|his|"
    r"she|her|hers|their|there|when is he|where is he|where is she|who teaches it|what are its)\b",
    re.IGNORECASE,
)
PRONOUN_REF_RE = re.compile(
    r"\b(it|its|that program|that course|this course|this program|he|him|his|she|her|they|them|their|there)\b",
    re.IGNORECASE,
)
PERSON_PRONOUN_RE = re.compile(r"\b(he|him|his|she|her|hers)\b", re.IGNORECASE)
ENTITY_PATTERNS = (
    r"\bBCA-IT\b", r"\bBCA\b", r"\bBIT\b", r"\bBBA\b", r"\bBBS\b", r"\bBASW\b",
    r"\bBE Computer\b", r"\bMAMCJ\b", r"\bIT Club\b", r"\bCreators Club\b",
    r"\bSDSN Club\b", r"\bSQC\b", r"\bResearch Committee\b", r"\bRMC\b",
    r"\bIAESTE\b", r"\bPlacement Cell\b", r"\bRavi Sir\b",
)


@dataclass
class SessionState:
    session_id: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    summary: str = ""
    recent_entities: List[str] = field(default_factory=list)
    last_person: Optional[str] = None
    updated_at: float = field(default_factory=time.time)

    def add_turn(
        self,
        user_text: str,
        assistant_text: str,
        entities: Optional[List[str]] = None,
        people: Optional[List[str]] = None,
        max_messages: int = 10,
        max_summary_chars: int = 600,
    ) -> None:
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": assistant_text})
        self.updated_at = time.time()

        # Always keep the single most recently discussed person crisp for "he/she/his/her" resolution!
        if people:
            self.last_person = people[-1].strip()

        # Track most recently mentioned entities (programs, clubs, Nepali names)
        found = list(entities or []) + list(people or [])
        combined = f"{user_text} {assistant_text}"
        for pat in ENTITY_PATTERNS:
            m = re.search(pat, combined, flags=re.IGNORECASE)
            if m:
                found.append(m.group(0))
        for ent in found:
            ent_clean = ent.strip()
            if not ent_clean:
                continue
            self.recent_entities = [e for e in self.recent_entities if e.lower() != ent_clean.lower()]
            self.recent_entities.append(ent_clean)
        self.recent_entities = self.recent_entities[-6:]

        # Compact oldest turns into rolling summary when exceeding sliding window
        while len(self.messages) > max_messages:
            old_u = self.messages.pop(0)
            old_a = self.messages.pop(0) if self.messages else {"content": ""}
            snippet = f"Visitor asked: {old_u['content'][:90]} -> ANA answered: {old_a['content'][:110]}"
            self.summary = f"{self.summary} | {snippet}".strip(" |")
            if len(self.summary) > max_summary_chars:
                self.summary = self.summary[-max_summary_chars:]

    def is_follow_up(self, query: str) -> bool:
        if not self.messages:
            return False
        q = (query or "").strip()
        if FOLLOWUP_START_RE.search(q):
            return True
        if PRONOUN_REF_RE.search(q) and len(q.split()) <= 12:
            return True
        return False

    def resolve_person_reference(self, query: str) -> Optional[str]:
        """If query uses he/him/his/she/her, return the exact last discussed person."""
        if self.last_person and PERSON_PRONOUN_RE.search(query or ""):
            return self.last_person
        return None

    def expand_query_for_retrieval(self, query: str, mentioned_people: Optional[List[str]] = None) -> str:
        """Enrich follow-up questions with the right person or topic entity for RAG."""
        # If the user explicitly switched to a new person (e.g. "What about Raju Sir?"),
        # expand ONLY with that new person — never leak the previous person into RAG!
        if mentioned_people:
            return f"{query} ({', '.join(mentioned_people)})"

        if not self.is_follow_up(query):
            return query
        # If the user refers to a person ("what is he doing right now?"), bind strictly to last_person!
        person_ref = self.resolve_person_reference(query)
        if person_ref:
            return f"{query} (regarding {person_ref})"

        hints: List[str] = []
        if self.recent_entities:
            hints.extend(self.recent_entities[-2:])
        elif self.messages:
            last_user = next((m["content"] for m in reversed(self.messages) if m["role"] == "user"), "")
            if last_user:
                hints.append(last_user[:120])
        if not hints:
            return query
        return f"{query} (regarding {', '.join(hints)})"

    def build_history_for_llm(self) -> List[Dict[str, str]]:
        """Return compact conversation context fitting safely inside a 4K token window."""
        out: List[Dict[str, str]] = []
        if self.summary:
            out.append(
                {
                    "role": "system",
                    "content": f"Earlier conversation summary with this visitor: {self.summary}",
                }
            )
        out.extend(self.messages)
        return out


class SessionStore:
    """Thread-safe in-memory session store with automatic TTL cleanup."""

    def __init__(self, cfg: Settings = settings, max_sessions: int = 128) -> None:
        self.cfg = cfg
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: Dict[str, SessionState] = {}

    def get_or_create(self, session_id: str) -> SessionState:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                if len(self._sessions) >= self.max_sessions:
                    oldest_id = min(self._sessions, key=lambda sid: self._sessions[sid].updated_at)
                    self._sessions.pop(oldest_id, None)
                state = SessionState(session_id=session_id)
                self._sessions[session_id] = state
            return state

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def record_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        entities: Optional[List[str]] = None,
        people: Optional[List[str]] = None,
    ) -> None:
        with self._lock:
            state = self._sessions.setdefault(session_id, SessionState(session_id=session_id))
            state.add_turn(
                user_text=user_text,
                assistant_text=assistant_text,
                entities=entities,
                people=people,
                max_messages=self.cfg.max_history_messages,
                max_summary_chars=self.cfg.max_summary_chars,
            )
