"""Core ANA Receptionist orchestrator: Lexicon + Time/Schedule + Memory + Hybrid RAG + LLM + Safe Cache."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Dict, Iterator, List, Optional, Tuple

from src.avatar import FastWav2LipService
from src.cache import SafeResponseCache
from src.config import Settings, settings
from src.lexicon import NepaliLexicon
from src.llm import LocalLLMService
from src.memory import SessionStore
from src.notices import NoticeStore
from src.ocr import OCRService
from src.rag import HybridRAGService
from src.schedule import (
    ScheduleService,
    answer_direct_time_query,
    get_kathmandu_now,
    is_direct_time_query,
    is_pure_greeting,
    time_aware_greeting,
)
from src.stt import SpeechToTextService
from src.tts import TextToSpeechService

logger = logging.getLogger(__name__)

# Casual conversational remarks / compliments / acknowledgments / farewells / bot identity
SMALL_TALK_PATTERNS = (
    r"^(?:how are you(?:\s+doing)?|how'?s it going|how do you do|what'?s up)\b",
    r"^(?:what(?:'s| is) your name|who are you|introduce yourself)\b",
    r"^(?:thank(?:s| you)(?:\s+(?:so|very)\s+much)?|many thanks|appreciate it)\b",
    r"^(?:ok(?:ay)?|alright|got it|i see|i heard (?:it|that)|understood|makes sense|cool|nice|awesome|great|wonderful|amazing|perfect)\b",
    r"^(?:that(?:'s| is)\s+(?:great|nice|awesome|good|cool|helpful|wonderful|amazing|interesting))\b",
    r"^(?:bye|bye[- ]?bye|goodbye|see you|take care|okay[,\s]+bye|alright[,\s]+bye|have a (?:good|great|nice) day)\b",
    r"\b(?:your voice|the voice|great assistant|good assistant|love you|like you|you are (?:so )?(?:good|great|helpful|smart|nice|sweet))\b",
)
COLLEGE_FACT_WORDS = (
    "kcc", "kantipur", "college", "bca", "bit", "bba", "bbs", "basw", "mamcj", "course", "program",
    "admission", "eligibility", "semester", "fee", "fees", "scholarship", "facility", "facilities",
    "faculty", "teacher", "teachers", "principal", "chairperson", "president", "director", "hod",
    "club", "committee", "department", "schedule", "routine", "timetable", "class", "contact",
    "phone", "email", "address", "location", "putalisadak", "career", "internship", "placement",
    "sir", "ma'am", "maam", "professor", "lecturer", "student", "students",
    "notice", "notices", "announcement", "announcements", "circular", "holiday", "exam", "deadline", "expired",
)


EXPIRED_NOTICE_QUERY_RE = re.compile(
    r"\b(?:expired|old|past|previous|earlier|archived|outdated|ended)\s+(?:\w+\s+){0,2}(?:notice|notices|announcement|announcements|circular|circulars)\b"
    r"|\b(?:notice|notices|announcement|announcements)\b.*\b(?:expired|expire|outdated|past|old)\b"
    r"|\bany\s+expired\s+(?:notice|notices|announcement|announcements)\b",
    re.IGNORECASE,
)

GENERAL_NOTICE_QUERY_RE = re.compile(
    r"\b(?:any|what|show|tell|list|latest|new|recent|current|today'?s|active|college|kcc)\b.*\b(?:notice|notices|announcement|announcements|circular|circulars|updates?)\b"
    r"|^(?:notices?|announcements?|latest notices?|new notices?|any notices?)\??$",
    re.IGNORECASE,
)

MENTIONS_NOTICE_WORD_RE = re.compile(r"\b(?:notice|notices|announcement|announcements|circular|circulars)\b", re.IGNORECASE)


def asks_about_expired_notice(query: str) -> bool:
    return bool(EXPIRED_NOTICE_QUERY_RE.search(query or ""))


def is_general_notice_query(query: str) -> bool:
    return bool(GENERAL_NOTICE_QUERY_RE.search(query or ""))


# Personal/physical visitor trait boundary (ANA has no camera/biometrics and never guesses gender/age/looks)
PERSONAL_TRAIT_PATTERNS = (
    r"\b(?:guess|tell|know|predict|detect|identify|figure out)\b.*\b(?:my|me)\b.*\b(?:gender|sex|age|appearance|looks?|height|weight|clothes|wearing|race|ethnicity|caste|religion|voice|accent|nationality)\b",
    r"\b(?:what(?:'s| is) my (?:gender|sex|age|height|weight|appearance)|how old (?:am i|do i look)|what am i wearing|how do i look)\b",
    r"\b(?:can you see me|do you see me|are you watching me|am i (?:a )?(?:boy|girl|male|female|man|woman|handsome|pretty|old|young))\b",
    r"\b(?:guess my gender|my gender|tell my gender)\b",
)


CORRECTION_PATTERNS = (
    r"\b(?:i\s+(?:did\s+not|didn'?t)\s+ask(?:\s+about|\s+for)?)\b",
    r"\b(?:that'?s\s+not\s+what\s+i\s+(?:asked|meant|said))\b",
    r"\b(?:stop\s+talking\s+about|don'?t\s+talk\s+about|not\s+asking\s+about)\b",
    r"^(?:no[,\s]+not\s+that|never\s*mind|forget\s+it|wrong\s+topic)\b",
)


def is_correction_or_rejection(query: str) -> bool:
    clean = re.sub(r"[^a-z0-9'\s]", " ", (query or "").lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    return any(re.search(pat, clean) for pat in CORRECTION_PATTERNS)


def is_personal_trait_query(query: str) -> bool:
    clean = re.sub(r"[^a-z0-9'\s]", " ", (query or "").lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    return any(re.search(pat, clean) for pat in PERSONAL_TRAIT_PATTERNS)


def personal_trait_boundary_answer() -> str:
    return (
        "I can't see you or guess personal details like your gender, age, or appearance, "
        "since I only process the text of your questions. How can I help you with Kantipur City College today?"
    )


def _split_completed_sentences(buffer: str) -> Tuple[List[str], str]:
    """Extract complete sentences from a streaming buffer, preserving abbreviations like Dr./Er./Mr."""
    protected = re.sub(r"\b(Dr|Er|Mr|Ms|Mrs|Prof|Sr|Dy|Tel|St)\.", r"\1<DOT>", buffer)
    # Match sentence endings followed by whitespace (confirming sentence boundary is finished)
    parts = re.split(r"(?<=[.!?])\s+", protected)
    if len(parts) <= 1:
        return [], buffer
    completed = [p.replace("<DOT>", ".").strip() for p in parts[:-1] if p.strip()]
    remainder = parts[-1].replace("<DOT>", ".")
    return completed, remainder


def is_small_talk(query: str, mentioned_people: List[str]) -> bool:
    if mentioned_people:
        return False
    clean = re.sub(r"[^a-z0-9'\s\-]", "", (query or "").lower()).strip()
    if not clean:
        return False
    # Never classify as small talk if it mentions any college topic or person title
    if any(re.search(rf"\b{re.escape(w)}\b", clean) for w in COLLEGE_FACT_WORDS):
        return False
    return any(re.search(pat, clean) for pat in SMALL_TALK_PATTERNS)


class ReceptionistEngine:
    """Single clean entrypoint coordinating every subsystem with shared VRAM discipline."""

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.gpu_lock = threading.Lock()
        self.lexicon = NepaliLexicon.from_data_dir(cfg.data_dir)
        self.notices = NoticeStore(cfg=cfg)
        self.ocr = OCRService(cfg=cfg)
        self.rag = HybridRAGService(cfg=cfg, lexicon=self.lexicon, notice_store=self.notices)
        self.schedule = ScheduleService(cfg=cfg)
        self.sessions = SessionStore(cfg=cfg)
        self.cache = SafeResponseCache(cfg=cfg)
        self.llm = LocalLLMService(cfg=cfg, gpu_lock=self.gpu_lock)
        self.stt = SpeechToTextService(cfg=cfg, lexicon=self.lexicon, gpu_lock=self.gpu_lock)
        self.tts = TextToSpeechService(cfg=cfg, gpu_lock=self.gpu_lock)
        self.avatar = FastWav2LipService(cfg=cfg, gpu_lock=self.gpu_lock)

    def reload_knowledge(self) -> Dict[str, object]:
        """Rebuild Nepali lexicon + unified Hybrid RAG (permanent + notices) and clear stale cache."""
        self.lexicon = NepaliLexicon.from_data_dir(self.cfg.data_dir)
        self.rag.lexicon = self.lexicon
        self.stt.lexicon = self.lexicon
        chunks = self.rag.rebuild_index()
        self.cache.clear()
        return {
            "status": "ok",
            "chunks": chunks,
            "people_in_lexicon": len(self.lexicon.people),
            "notices": self.notices.counts(),
        }

    def warmup_background(self) -> None:
        """Warm up CPU + GPU models sequentially so first live turn is snappy with zero VRAM spikes."""
        def _worker():
            try:
                self.rag.ensure_ready()
                self.tts.preload()
                self.stt.preload()
                self.llm.warmup()
                self.avatar.preload()
                logger.info("All ANA subsystems warmed up and ready.")
            except Exception:
                logger.exception("Background warmup encountered an issue.")

        threading.Thread(target=_worker, name="ana-warmup", daemon=True).start()

    def status(self) -> Dict[str, object]:
        return {
            "status": "ok",
            "institution": self.cfg.institution_name,
            "llm": self.llm.health(),
            "rag": self.rag.status(),
            "stt": self.stt.status(),
            "tts": self.tts.status(),
            "avatar": self.avatar.status(),
            "ocr": self.ocr.status(),
            "notices": self.notices.counts(),
            "response_cache_entries": self.cache.count(),
        }

    def _retrieve_context(
        self,
        repaired_query: str,
        session,
        mentioned_people: List[str],
    ) -> Tuple[List[str], List[str], int, bool]:
        """Retrieve time-aware Hybrid RAG chunks (active notices by default; expired ONLY when asked)."""
        t_rag = time.perf_counter()
        today = get_kathmandu_now(self.cfg).date()
        wants_expired = asks_about_expired_notice(repaired_query)
        wants_general_notices = is_general_notice_query(repaired_query)
        retrieval_query = session.expand_query_for_retrieval(repaired_query, mentioned_people=mentioned_people)

        chunk_texts: List[str] = []
        sources: List[str] = []
        used_notice = False

        if wants_expired:
            used_notice = True
            hits = self.rag.retrieve(
                retrieval_query,
                top_k=self.cfg.rag_top_k,
                include_expired_notices=True,
                today=today,
            )
            expired_hits = [h for h in hits if h.chunk.kind == "notice" and "[EXPIRED NOTICE" in h.chunk.text]
            if expired_hits:
                chunk_texts.extend(h.chunk.text for h in expired_hits)
                sources.extend(h.chunk.source for h in expired_hits)
            # Always include the structured expired notices summary when visitor asks about expired/old notices
            chunk_texts.insert(0, self.notices.build_expired_notices_summary(today))
            sources.insert(0, "notices_expired")
        elif wants_general_notices:
            used_notice = True
            chunk_texts.append(self.notices.build_active_notices_summary(today))
            sources.append("notices_active")
            hits = self.rag.retrieve(
                retrieval_query,
                top_k=self.cfg.rag_top_k,
                include_expired_notices=False,
                today=today,
            )
            for h in hits:
                if h.chunk.kind == "notice":
                    chunk_texts.append(h.chunk.text)
                    sources.append(h.chunk.source)
        else:
            hits = self.rag.retrieve(
                retrieval_query,
                top_k=self.cfg.rag_top_k,
                include_expired_notices=False,
                today=today,
            )
            # If nothing active matched AND the visitor explicitly asked about a "notice"/"announcement"
            # (e.g. "What was the hackathon notice?"), check archived expired notices ONLY then.
            if not hits and MENTIONS_NOTICE_WORD_RE.search(repaired_query):
                exp_hits = self.rag.retrieve(
                    retrieval_query,
                    top_k=3,
                    include_expired_notices=True,
                    today=today,
                )
                hits = [h for h in exp_hits if h.chunk.kind == "notice" and "[EXPIRED NOTICE" in h.chunk.text]
            for h in hits:
                if h.chunk.kind == "notice":
                    used_notice = True
                chunk_texts.append(h.chunk.text)
                sources.append(h.chunk.source)

        rag_ms = int((time.perf_counter() - t_rag) * 1000)
        return chunk_texts, list(dict.fromkeys(sources)), rag_ms, used_notice

    def answer_text(self, raw_message: str, session_id: str) -> Tuple[str, Dict[str, object]]:
        """Process a visitor message and return (answer, metadata) — fast text-first step."""
        t0 = time.perf_counter()
        cleaned_input = (raw_message or "").strip()
        if not cleaned_input:
            raise ValueError("Message cannot be empty.")

        repaired_query, name_fixes = self.lexicon.repair_transcript(cleaned_input)
        session = self.sessions.get_or_create(session_id)
        is_followup = session.is_follow_up(repaired_query)
        mentioned_people = self.lexicon.find_mentioned_people(repaired_query)

        # 0. Guardrail: Personal/physical visitor trait questions (never pull SDSN "Gender Justice" or guess traits!)
        if is_personal_trait_query(repaired_query):
            answer = personal_trait_boundary_answer()
            self.sessions.record_turn(session_id, repaired_query, answer)
            return answer, self._meta(
                route="guardrail",
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                cached_video_url=self.avatar.cached_video_url(answer),
            )

        # 0b. Visitor correction/rejection ("I did not ask about placement cell!") — clear stuck topic & apologize!
        if is_correction_or_rejection(repaired_query):
            session.recent_entities.clear()
            answer = "My apologies for the mix-up! What would you like to ask about Kantipur City College instead?"
            self.sessions.record_turn(session_id, repaired_query, answer)
            return answer, self._meta(
                route="correction",
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                cached_video_url=self.avatar.cached_video_url(answer),
            )

        # 1. Fast path: Time-aware greeting
        if is_pure_greeting(repaired_query):
            answer = time_aware_greeting(repaired_query)
            self.sessions.record_turn(session_id, repaired_query, answer)
            return answer, self._meta(
                route="greeting",
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                cached_video_url=self.avatar.cached_video_url(answer),
            )

        # 2. Fast path: Direct local time / date inquiry
        if is_direct_time_query(repaired_query):
            answer = answer_direct_time_query()
            self.sessions.record_turn(session_id, repaired_query, answer)
            return answer, self._meta(
                route="clock",
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                cached_video_url=self.avatar.cached_video_url(answer),
            )

        # 3. Live teacher schedule / availability / meeting path:
        # Python computes exact current/remaining/meeting slots and lets the LLM answer ANY phrasing accurately!
        resolved_person: Optional[str] = mentioned_people[-1] if mentioned_people else session.resolve_person_reference(repaired_query)
        last_user_msg = next((m["content"] for m in reversed(session.messages) if m["role"] == "user"), "")
        is_name_correction_after_sched = bool(
            resolved_person
            and re.search(r"\b(i meant|meant|sorry|actually|not .*?)\b", repaired_query, flags=re.IGNORECASE)
            and self.schedule.is_schedule_query(last_user_msg, resolved_person=resolved_person)
        )
        if self.schedule.is_schedule_query(repaired_query, resolved_person=resolved_person) or is_name_correction_after_sched:
            live_sched = self.schedule.build_live_schedule_context(repaired_query, person_override=resolved_person)
            if live_sched:
                matched_person, sched_ctx = live_sched
                history = session.build_history_for_llm()
                answer, llm_meta = self.llm.generate_reply(
                    user_query=repaired_query,
                    rag_chunks=[sched_ctx],
                    history=history,
                )
                self.sessions.record_turn(session_id, repaired_query, answer, people=[matched_person])
                return answer, self._meta(
                    route="schedule_live",
                    t0=t0,
                    repaired_query=repaired_query,
                    name_fixes=name_fixes,
                    sources=["schedule"],
                    llm=llm_meta,
                    is_followup=is_followup,
                    cached_video_url=self.avatar.cached_video_url(answer),
                )

        # 4. Conversational small-talk path (acknowledgments, compliments, thanks, bye, bot identity)
        # Skip RAG completely so casual remarks never trigger random college paragraphs!
        if is_small_talk(repaired_query, mentioned_people):
            history = session.build_history_for_llm()
            answer, llm_meta = self.llm.generate_reply(
                user_query=repaired_query,
                rag_chunks=[],
                history=history,
                small_talk=True,
            )
            self.sessions.record_turn(session_id, repaired_query, answer)
            return answer, self._meta(
                route="small_talk",
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                llm=llm_meta,
                is_followup=is_followup,
                cached_video_url=self.avatar.cached_video_url(answer),
            )

        # 5. Safe response cache (only for standalone non-time-sensitive queries)
        cached_ans = self.cache.get(repaired_query, is_follow_up=is_followup)
        if cached_ans:
            turn_people = list(dict.fromkeys(mentioned_people + self.lexicon.find_mentioned_people(cached_ans)))
            self.sessions.record_turn(session_id, repaired_query, cached_ans, people=turn_people)
            return cached_ans, self._meta(
                route="response_cache",
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                cached_video_url=self.avatar.cached_video_url(cached_ans),
            )

        # 6. Unified Hybrid RAG (BM25 phonetic + FAISS dense + time-aware notices) + Local LLM
        chunk_texts, sources, rag_ms, used_notice = self._retrieve_context(repaired_query, session, mentioned_people)
        history = session.build_history_for_llm()

        answer, llm_meta = self.llm.generate_reply(
            user_query=repaired_query,
            rag_chunks=chunk_texts,
            history=history,
            small_talk=(len(chunk_texts) == 0),
        )

        # Store in safe cache + session memory (NEVER cache temporary notice answers!)
        turn_people = list(dict.fromkeys(mentioned_people + self.lexicon.find_mentioned_people(answer)))
        if chunk_texts and not used_notice:
            self.cache.put(repaired_query, answer, is_follow_up=is_followup)
        self.sessions.record_turn(session_id, repaired_query, answer, people=turn_people)

        route_name = "notices_live" if used_notice else ("hybrid_rag_llm" if chunk_texts else "conversational_llm")
        return answer, self._meta(
            route=route_name,
            t0=t0,
            repaired_query=repaired_query,
            name_fixes=name_fixes,
            sources=sources,
            rag_ms=rag_ms,
            llm=llm_meta,
            is_followup=is_followup,
            cached_video_url=self.avatar.cached_video_url(answer),
        )

    def stream_answer_events(self, raw_message: str, session_id: str) -> Iterator[Dict[str, object]]:
        """Stream live LLM tokens + completed sentences as they form for low-latency Sentence-1 pipelining."""
        t0 = time.perf_counter()
        cleaned_input = (raw_message or "").strip()
        if not cleaned_input:
            raise ValueError("Message cannot be empty.")

        repaired_query, name_fixes = self.lexicon.repair_transcript(cleaned_input)
        session = self.sessions.get_or_create(session_id)
        is_followup = session.is_follow_up(repaired_query)
        mentioned_people = self.lexicon.find_mentioned_people(repaired_query)

        # Instant deterministic/cached paths emit a single final event in ~1-15ms
        instant_route: Optional[str] = None
        instant_answer: Optional[str] = None
        instant_people: Optional[List[str]] = None

        # Check if this is a live schedule/meeting query (streamed via LLM with exact live Python time facts!)
        resolved_person: Optional[str] = mentioned_people[-1] if mentioned_people else session.resolve_person_reference(repaired_query)
        last_user_msg = next((m["content"] for m in reversed(session.messages) if m["role"] == "user"), "")
        is_name_correction_after_sched = bool(
            resolved_person
            and re.search(r"\b(i meant|meant|sorry|actually)\b", repaired_query, flags=re.IGNORECASE)
            and self.schedule.is_schedule_query(last_user_msg, resolved_person=resolved_person)
        )
        live_sched_pair: Optional[Tuple[str, str]] = None

        if is_personal_trait_query(repaired_query):
            instant_route, instant_answer = "guardrail", personal_trait_boundary_answer()
        elif is_correction_or_rejection(repaired_query):
            session.recent_entities.clear()
            instant_route = "correction"
            instant_answer = "My apologies for the mix-up! What would you like to ask about Kantipur City College instead?"
        elif is_pure_greeting(repaired_query):
            instant_route, instant_answer = "greeting", time_aware_greeting(repaired_query)
        elif is_direct_time_query(repaired_query):
            instant_route, instant_answer = "clock", answer_direct_time_query()
        elif self.schedule.is_schedule_query(repaired_query, resolved_person=resolved_person) or is_name_correction_after_sched:
            live_sched_pair = self.schedule.build_live_schedule_context(repaired_query, person_override=resolved_person)
        elif not is_small_talk(repaired_query, mentioned_people):
            cached_ans = self.cache.get(repaired_query, is_follow_up=is_followup)
            if cached_ans:
                instant_route, instant_answer = "response_cache", cached_ans
                instant_people = list(dict.fromkeys(mentioned_people + self.lexicon.find_mentioned_people(cached_ans)))

        if instant_answer is not None and instant_route is not None:
            self.sessions.record_turn(session_id, repaired_query, instant_answer, people=instant_people)
            meta = self._meta(
                route=instant_route,
                t0=t0,
                repaired_query=repaired_query,
                name_fixes=name_fixes,
                is_followup=is_followup,
                cached_video_url=self.avatar.cached_video_url(instant_answer),
            )
            yield {"event": "final", "session_id": session_id, "answer": instant_answer, "meta": meta}
            return

        # Streaming LLM path (live schedule, small_talk, time-aware notices, OR hybrid_rag_llm)
        small_talk_flag = False if live_sched_pair else is_small_talk(repaired_query, mentioned_people)
        chunk_texts: List[str] = []
        sources: List[str] = []
        rag_ms = 0
        used_notice = False

        if live_sched_pair:
            matched_sched_person, sched_ctx = live_sched_pair
            chunk_texts = [sched_ctx]
            sources = ["schedule"]
            route = "schedule_live"
        else:
            matched_sched_person = None
            if not small_talk_flag:
                chunk_texts, sources, rag_ms, used_notice = self._retrieve_context(repaired_query, session, mentioned_people)
            if small_talk_flag:
                route = "small_talk"
            elif used_notice:
                route = "notices_live"
            else:
                route = "hybrid_rag_llm" if chunk_texts else "conversational_llm"
        history = session.build_history_for_llm()
        yield {"event": "meta", "session_id": session_id, "route": route, "rag_ms": rag_ms, "name_fixes": name_fixes}

        sentence_buf = ""
        sent_idx = 0
        emitted_chars = 0
        emitted_sentences: List[str] = []
        final_answer = ""
        llm_meta: Dict[str, object] = {}

        for item in self.llm.stream_reply(
            user_query=repaired_query,
            rag_chunks=chunk_texts,
            history=history,
            small_talk=(small_talk_flag or len(chunk_texts) == 0),
        ):
            if item["type"] == "token":
                tok = str(item["text"])
                yield {"event": "token", "text": tok}
                sentence_buf += tok
                completed, sentence_buf = _split_completed_sentences(sentence_buf)
                for s in completed:
                    s_clean = re.sub(r"\s+", " ", s.replace("*", "").replace("#", "")).strip()
                    if s_clean and (not emitted_sentences or emitted_chars + len(s_clean) <= self.cfg.max_spoken_chars):
                        yield {
                            "event": "sentence",
                            "index": sent_idx,
                            "text": s_clean,
                            "cached_video_url": self.avatar.cached_video_url(s_clean),
                        }
                        emitted_sentences.append(s_clean)
                        emitted_chars += len(s_clean) + 1
                        sent_idx += 1
            elif item["type"] == "done":
                final_answer = str(item["answer"])
                llm_meta = dict(item.get("llm", {}))

        # Emit any trailing final sentence only if it fits the exact same cap
        tail = re.sub(r"\s+", " ", sentence_buf.replace("*", "").replace("#", "")).strip()
        if tail and (not emitted_sentences or emitted_chars + len(tail) <= self.cfg.max_spoken_chars):
            if tail[-1] not in ".!?":
                tail += "."
            yield {
                "event": "sentence",
                "index": sent_idx,
                "text": tail,
                "cached_video_url": self.avatar.cached_video_url(tail),
            }
            emitted_sentences.append(tail)
            sent_idx += 1

        # Guarantee displayed text and spoken voice/Wav2Lip match 100% word-for-word
        if emitted_sentences:
            final_answer = " ".join(emitted_sentences)

        turn_people = list(
            dict.fromkeys(
                ([matched_sched_person] if matched_sched_person else [])
                + mentioned_people
                + self.lexicon.find_mentioned_people(final_answer)
            )
        )
        if chunk_texts and not small_talk_flag and not live_sched_pair and not used_notice:
            self.cache.put(repaired_query, final_answer, is_follow_up=is_followup)
        self.sessions.record_turn(session_id, repaired_query, final_answer, people=turn_people)

        meta = self._meta(
            route=route,
            t0=t0,
            repaired_query=repaired_query,
            name_fixes=name_fixes,
            sources=sources,
            rag_ms=rag_ms,
            llm=llm_meta,
            is_followup=is_followup,
            cached_video_url=self.avatar.cached_video_url(final_answer),
        )
        yield {"event": "final", "session_id": session_id, "answer": final_answer, "meta": meta, "sentences_emitted": sent_idx}

    def render_avatar_video(self, text: str) -> Dict[str, object]:
        """Synthesize Kokoro TTS + in-memory Wav2Lip video (returns immediately on video cache hit)."""
        cached_url = self.avatar.cached_video_url(text)
        if cached_url:
            return {"video_url": cached_url, "cached": True, "tts_ms": 0, "wav2lip_ms": 0, "total_ms": 0}

        t0 = time.perf_counter()
        wav_bytes, tts_ms = self.tts.synthesize_wav(text)
        w2l = self.avatar.render_from_wav_bytes(wav_bytes, text=text)
        return {
            "video_url": w2l["video_url"],
            "cached": bool(w2l.get("cached", False)),
            "tts_ms": tts_ms,
            "wav2lip_ms": int(w2l.get("elapsed_ms", 0)),
            "total_ms": int((time.perf_counter() - t0) * 1000),
        }

    def synthesize_audio_only(self, text: str) -> Tuple[bytes, int]:
        return self.tts.synthesize_wav(text)

    def transcribe_audio(self, audio_bytes: bytes, suffix: str = ".webm") -> Dict[str, object]:
        return self.stt.transcribe_bytes(audio_bytes, suffix=suffix)

    def reset_session(self, session_id: str) -> None:
        self.sessions.reset(session_id)

    def _meta(
        self,
        route: str,
        t0: float,
        repaired_query: str,
        name_fixes: List[str],
        cached_video_url: Optional[str] = None,
        sources: Optional[List[str]] = None,
        rag_ms: int = 0,
        llm: Optional[Dict[str, object]] = None,
        is_followup: bool = False,
    ) -> Dict[str, object]:
        return {
            "route": route,
            "repaired_query": repaired_query,
            "name_fixes": name_fixes,
            "is_followup": is_followup,
            "sources": sources or [],
            "rag_ms": rag_ms,
            "llm": llm or {},
            "text_elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "cached_video_url": cached_video_url,
        }
