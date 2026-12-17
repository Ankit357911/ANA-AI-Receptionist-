"""Real-time Kathmandu clock, time-aware greetings, and teacher schedule service."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from rapidfuzz import fuzz

from src.config import Settings, settings
from src.lexicon import nepali_phonetic_key

SCHEDULE_TERMS = (
    "schedule", "timetable", "routine", "class", "classes", "lecture",
    "available", "free", "busy", "right now", "currently", "now", "where",
    "next class", "working hours", "break", "lunch", "doing", "today",
    "meet", "meeting", "talk to", "see him", "see her", "catch him", "catch her",
    "when will", "when is", "when can", "what time",
)
TEACHER_HINTS = ("sir", "maam", "ma'am", "mam", "teacher", "lecturer", "professor", "ravi", "rabi")
ACTION_STOPWORDS = {
    "where", "what", "when", "who", "is", "are", "was", "will", "be", "the", "about",
    "of", "for", "does", "do", "doing", "can", "tell", "me", "schedule", "routine",
    "timetable", "class", "access", "show", "open", "check", "give", "view", "see",
    "find", "get", "fetch", "display", "read", "please", "hey", "ana", "my", "to", "a",
}
TIME_QUESTION_RE = re.compile(
    r"\b(what(?:'s| is) the time|current time|time right now|what day is|what(?:'s| is) today(?:'s)? date|today'?s date)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScheduleEntry:
    teacher: str
    start: time
    end: time
    activity: str


def get_kathmandu_now(cfg: Settings = settings) -> datetime:
    return datetime.now(ZoneInfo(cfg.timezone))


def format_clock(value: time) -> str:
    return datetime.combine(datetime.today(), value).strftime("%I:%M %p").lstrip("0")


def time_of_day_period(now: Optional[datetime] = None) -> str:
    now = now or get_kathmandu_now()
    hour = now.hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


def build_time_context(now: Optional[datetime] = None) -> str:
    now = now or get_kathmandu_now()
    period = time_of_day_period(now)
    date_str = now.strftime("%A, %B %d, %Y")
    time_str = now.strftime("%I:%M %p").lstrip("0")
    office_status = "within typical daytime college hours (6:00 AM - 6:00 PM)" if 6 <= now.hour < 18 else "outside standard daytime class hours (6:00 AM - 6:00 PM)"
    return f"Current local time in Kathmandu (NPT): {date_str}, {time_str} ({period}, {office_status})."


def is_pure_greeting(query: str) -> bool:
    clean = re.sub(r"[^a-z\s]", "", (query or "").lower()).strip()
    clean = re.sub(r"(.)\1{2,}", r"\1\1", clean)
    if not clean:
        return False
    greetings = {
        "hi", "hello", "hey", "namaste", "namaskar", "hii", "helo",
        "good morning", "good afternoon", "good evening", "good night",
        "hi ana", "hello ana", "hey ana", "namaste ana",
    }
    if clean in greetings:
        return True
    if clean.startswith("good ") and len(clean.split()) == 2:
        tail = clean.split()[1]
        if any(fuzz.ratio(tail, w) >= 80 for w in ("morning", "afternoon", "evening", "night")):
            return True
    return False


def time_aware_greeting(query: str, now: Optional[datetime] = None) -> str:
    now = now or get_kathmandu_now()
    period = time_of_day_period(now)
    clean = re.sub(r"[^a-z\s]", "", (query or "").lower()).strip()

    if "night" in clean:
        return "Namaste and good night! If there is anything quick you need about Kantipur City College before you head off, I am happy to help."
    if "namaste" in clean or "namaskar" in clean:
        return f"Namaste! Good {period}, and welcome to Kantipur City College. I am ANA, your front-desk assistant. How may I help you today?"
    if period == "morning":
        return "Namaste and good morning! Welcome to Kantipur City College. I am ANA. How can I assist you today?"
    if period == "afternoon":
        return "Namaste and good afternoon! Welcome to Kantipur City College. I am ANA. How can I help you today?"
    if period == "evening":
        return "Namaste and good evening! Welcome to Kantipur City College. I am ANA. How may I assist you this evening?"
    return "Namaste! Welcome to Kantipur City College. I am ANA. How can I help you today?"


def is_direct_time_query(query: str) -> bool:
    return bool(TIME_QUESTION_RE.search(query or ""))


def answer_direct_time_query(now: Optional[datetime] = None) -> str:
    now = now or get_kathmandu_now()
    date_str = now.strftime("%A, %B %d, %Y")
    time_str = now.strftime("%I:%M %p").lstrip("0")
    return f"Right now in Kathmandu, it is {time_str} on {date_str}."


class ScheduleService:
    """Parses data/schedule.txt and answers live or specific-time teacher schedule questions."""

    def __init__(self, schedule_path: Optional[Path] = None, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.schedule_path = schedule_path or (cfg.data_dir / "schedule.txt")

    def load_schedules(self) -> Dict[str, List[ScheduleEntry]]:
        if not self.schedule_path.exists():
            return {}

        lines = [ln.strip() for ln in self.schedule_path.read_text(encoding="utf-8", errors="ignore").splitlines()]
        schedules: Dict[str, List[ScheduleEntry]] = {}
        current_teacher = "Ravi Sir"
        time_re = re.compile(r"^(\d{1,2}:\d{2}\s*[AP]M)\s*-\s*(\d{1,2}:\d{2}\s*[AP]M)$", re.IGNORECASE)

        idx = 0
        while idx < len(lines):
            name_m = re.match(r"^Name:\s*(.+)$", lines[idx], flags=re.IGNORECASE)
            if name_m:
                current_teacher = " ".join(p.capitalize() for p in name_m.group(1).split())
                schedules.setdefault(current_teacher.lower(), [])
                idx += 1
                continue

            tm = time_re.match(lines[idx])
            if not tm:
                idx += 1
                continue

            cursor = idx + 1
            while cursor < len(lines) and not lines[cursor]:
                cursor += 1
            activity = ""
            if cursor < len(lines):
                activity = re.sub(r"^Class:\s*", "", lines[cursor], flags=re.IGNORECASE).strip()

            if activity:
                schedules.setdefault(current_teacher.lower(), []).append(
                    ScheduleEntry(
                        teacher=current_teacher,
                        start=self._parse_time(tm.group(1)),
                        end=self._parse_time(tm.group(2)),
                        activity=activity,
                    )
                )
            idx = cursor + 1
        return schedules

    def is_schedule_query(self, query: str, resolved_person: Optional[str] = None) -> bool:
        low = (query or "").lower()
        if "teaching methodology" in low or "teaching approach" in low:
            return False
        if re.search(r"\bwhere\s+is\s+(kcc|kantipur|the\s+college)\b", low):
            return False
        has_sched_term = any(t in low for t in SCHEDULE_TERMS)
        if not has_sched_term:
            return False
        # Direct live-activity / schedule / meeting ask with a resolved person
        if resolved_person and any(
            t in low
            for t in (
                "doing", "right now", "currently", "schedule", "timetable", "routine",
                "available", "free", "busy", "class", "where", "meet", "meeting",
                "when will", "when is", "when can", "what time", "today", "tomorrow", "next",
            )
        ):
            return True
        if any(h in low for h in TEACHER_HINTS):
            return True
        if any(k in low for k in ("timetable", "routine", "schedule", "free", "busy")):
            return bool(self._extract_teacher(query) or "teacher" in low or "class" in low)
        return False

    def build_live_schedule_context(
        self,
        query: str,
        now: Optional[datetime] = None,
        person_override: Optional[str] = None,
    ) -> Optional[Tuple[str, str]]:
        """Compute exact time-aware schedule facts in Python for the LLM to answer any phrasing accurately.

        Returns (matched_person_name, structured_context_block) or None if no schedule file exists.
        """
        schedules = self.load_schedules()
        if not schedules:
            return None

        now = now or get_kathmandu_now(self.cfg)
        teacher_query = person_override
        if not teacher_query:
            known_match = self._match_known_teacher_in_query(query, schedules)
            teacher_query = known_match or self._extract_teacher(query)

        entries: List[ScheduleEntry] = []
        if teacher_query:
            entries = self._find_teacher(teacher_query, schedules)
            if not entries:
                ctx = (
                    f"[Live Teacher Schedule Check — {format_clock(now.time())}]\n"
                    f"Teacher asked about: {teacher_query}\n"
                    f"Status: NO hourly daily timetable is on file for {teacher_query}.\n"
                    f"Instruction: Do NOT guess {teacher_query}'s current activity or meeting times. "
                    f"Politely state that you do not have a live hourly timetable on file for {teacher_query} "
                    f"and suggest checking with the KCC front desk at 986-0352875."
                )
                return teacher_query, ctx
        elif len(schedules) == 1:
            entries = next(iter(schedules.values()))

        if not entries:
            return None

        teacher = entries[0].teacher
        now_t = now.time()
        clock_now = format_clock(now_t)
        work_start = format_clock(entries[0].start)
        work_end = format_clock(entries[-1].end)

        current = next((e for e in entries if e.start <= now_t < e.end), None)
        if current:
            current_line = f"{current.activity} ({format_clock(current.start)} to {format_clock(current.end)})"
        elif now_t < entries[0].start:
            current_line = f"Not started working hours yet (first session starts at {work_start})"
        else:
            current_line = f"Working hours already ended for today (ended at {work_end})"

        remaining = [e for e in entries if e.start > now_t]
        remaining_str = (
            "; ".join(f"{format_clock(e.start)}-{format_clock(e.end)}: {e.activity}" for e in remaining)
            if remaining
            else f"None (his scheduled day ends at {work_end})"
        )

        # Clearly distinguish true breaks vs student-support/Q&A slots vs classes (never mislabel busy slots as "free"!)
        break_slots = [e for e in entries if "break" in e.activity.lower() or "lunch" in e.activity.lower()]
        support_slots = [
            e for e in entries
            if any(k in e.activity.lower() for k in ("question", "q&a", "support", "mentorship", "guidance"))
        ]

        if current:
            cur_low = current.activity.lower()
            if "break" in cur_low or "lunch" in cur_low:
                free_status = f"On break right now ({current.activity}, {format_clock(current.start)}-{format_clock(current.end)}), so likely free to talk briefly."
            elif any(k in cur_low for k in ("question", "q&a", "support", "mentorship", "guidance")):
                free_status = (
                    f"NOT completely free — currently busy with {current.activity} "
                    f"({format_clock(current.start)}-{format_clock(current.end)}), though this slot is specifically for helping students. "
                    f"After {format_clock(current.end)}, his scheduled workday ends."
                )
            else:
                free_status = f"BUSY teaching a class ({current.activity} until {format_clock(current.end)})."
        elif now_t < entries[0].start:
            free_status = f"Not on duty yet (workday starts at {work_start})."
        else:
            free_status = f"Scheduled workday has already ended (ended at {work_end})."

        breaks_str = "; ".join(f"{format_clock(e.start)}-{format_clock(e.end)} ({e.activity})" for e in break_slots)
        support_str = "; ".join(f"{format_clock(e.start)}-{format_clock(e.end)} ({e.activity})" for e in support_slots)
        full_routine = "\n".join(
            f"- {format_clock(e.start)} - {format_clock(e.end)}: {e.activity}" for e in entries
        )

        ctx = (
            f"[Live Verified Schedule for {teacher} — Current Time in Kathmandu: {clock_now}]\n"
            f"Daily Working Hours: {work_start} to {work_end}\n"
            f"Right Now ({clock_now}): {current_line}\n"
            f"Is {teacher} free right now? {free_status}\n"
            f"Remaining Slots Later Today (after {clock_now}): {remaining_str}\n"
            f"Daily Break Times (truly free slots): {breaks_str}\n"
            f"Daily Student Q&A / Guidance / Support Slots: {support_str}\n"
            f"Complete Daily Timetable (do NOT suggest times earlier than {clock_now} as available today!):\n"
            f"{full_routine}"
        )
        return teacher, ctx

    def answer_query(
        self,
        query: str,
        now: Optional[datetime] = None,
        person_override: Optional[str] = None,
    ) -> Optional[str]:
        schedules = self.load_schedules()
        if not schedules:
            return None

        now = now or get_kathmandu_now(self.cfg)
        low = query.lower()
        target_time = self._extract_time(query)

        # Resolve who is being asked about:
        # 1. Explicit person resolved by lexicon/memory (e.g. "Raju Kattel" from "What is he doing right now?")
        # 2. Direct match against any teacher actually present in schedule.txt (prevents "Access Ravi Sir" bug!)
        # 3. Regex fallback "<Name> Sir/Ma'am"
        teacher_query = person_override
        if not teacher_query:
            known_match = self._match_known_teacher_in_query(query, schedules)
            teacher_query = known_match or self._extract_teacher(query)

        entries: List[ScheduleEntry] = []
        matched_name = ""
        if teacher_query:
            entries = self._find_teacher(teacher_query, schedules)
            if entries:
                matched_name = entries[0].teacher
            else:
                return (
                    f"I don't have a live hourly timetable on file for {teacher_query}, "
                    "so I can't confirm their exact schedule right now. You can check with the KCC front desk at 986-0352875."
                )
        elif len(schedules) == 1:
            entries = next(iter(schedules.values()))
            matched_name = entries[0].teacher if entries else "Ravi Sir"

        if not entries:
            return None

        # Next class query
        if "next" in low:
            ref_time = target_time or now.time()
            upcoming = [e for e in entries if e.start > ref_time]
            if upcoming:
                nxt = upcoming[0]
                return f"Next on {matched_name}'s schedule is {nxt.activity} from {format_clock(nxt.start)} to {format_clock(nxt.end)}."
            return f"{matched_name} has no more scheduled sessions after {format_clock(ref_time)} today."

        # General schedule/routine overview (e.g. "Access Ravi Sir schedule", "Show Ravi Sir routine")
        asks_live_or_time = (
            target_time is not None
            or any(k in low for k in ("right now", "currently", "now", "doing", "where", "free", "busy", "available"))
        )
        asks_overview = any(k in low for k in ("schedule", "routine", "timetable", "working hours", "all classes"))
        if asks_overview and not asks_live_or_time:
            start_s = format_clock(entries[0].start)
            end_s = format_clock(entries[-1].end)
            current = next((e for e in entries if e.start <= now.time() < e.end), None)
            now_part = (
                f" Right now at {format_clock(now.time())}, he is in {current.activity} until {format_clock(current.end)}."
                if current
                else ""
            )
            classes = [e.activity for e in entries if "break" not in e.activity.lower()][:5]
            return (
                f"{matched_name}'s daily schedule runs from {start_s} to {end_s}, covering "
                f"{', '.join(classes)}, and more.{now_part}"
            )

        check_time = target_time or now.time()
        clock_label = format_clock(check_time)
        is_live = target_time is None
        prefix = f"Right now, it is {clock_label}." if is_live else f"At {clock_label},"

        current = next((e for e in entries if e.start <= check_time < e.end), None)
        if current:
            is_break = "break" in current.activity.lower()
            if is_break:
                return f"{prefix} {current.teacher} is on {current.activity} from {format_clock(current.start)} to {format_clock(current.end)}, so he may be available briefly."
            return f"{prefix} {current.teacher} is scheduled for {current.activity} from {format_clock(current.start)} to {format_clock(current.end)}."

        if check_time < entries[0].start:
            return f"{prefix} {matched_name}'s scheduled hours have not started yet. His first session ({entries[0].activity}) begins at {format_clock(entries[0].start)}."
        if check_time >= entries[-1].end:
            return f"{prefix} {matched_name}'s scheduled working hours have ended for the day (ended at {format_clock(entries[-1].end)})."

        return f"{prefix} {matched_name} does not have a class listed at that exact moment."

    def _match_known_teacher_in_query(self, query: str, schedules: Dict[str, List[ScheduleEntry]]) -> Optional[str]:
        q_pk_tokens = set(nepali_phonetic_key(query).split())
        for key, entries in schedules.items():
            clean_key = re.sub(r"\b(sir|maam|ma'am|mam|teacher|lecturer)\b", "", key, flags=re.IGNORECASE).strip()
            first_pk = nepali_phonetic_key(clean_key.split()[0]) if clean_key else ""
            if first_pk and first_pk in q_pk_tokens and entries:
                return entries[0].teacher
        return None

    def _find_teacher(self, name: str, schedules: Dict[str, List[ScheduleEntry]]) -> List[ScheduleEntry]:
        clean = re.sub(r"\b(sir|maam|ma'am|mam|teacher|lecturer|er|dr|prof)\b\.?", "", name, flags=re.IGNORECASE)
        q_pk = nepali_phonetic_key(clean)
        q_tokens = q_pk.split()
        if not q_pk:
            return []
        for key, entries in schedules.items():
            k_pk = nepali_phonetic_key(re.sub(r"\b(sir|maam|ma'am|mam|teacher|lecturer)\b", "", key, flags=re.IGNORECASE))
            if not k_pk:
                continue
            # Match full name, exact last/first token (e.g. "ravi" inside "ravi khanal" or "access ravi"), or fuzzy
            if q_pk == k_pk or k_pk in q_tokens or fuzz.ratio(q_pk, k_pk) >= 78:
                return entries
        return []

    @staticmethod
    def _extract_teacher(query: str) -> Optional[str]:
        m = re.search(r"\b([A-Za-z][A-Za-z\s]{0,35}?)\s+(sir|maam|ma'am|mam|teacher|lecturer)\b", query, flags=re.IGNORECASE)
        if m:
            words = [w for w in re.findall(r"[A-Za-z]+", m.group(1)) if w.lower() not in ACTION_STOPWORDS]
            if words:
                # Take the name token immediately before the honorific (not leading verbs)
                return " ".join(w.capitalize() for w in words[-2:]) + " " + m.group(2).capitalize()
        if re.search(r"\b(ravi|rabi)\b", query, flags=re.IGNORECASE):
            return "Ravi Sir"
        return None

    @staticmethod
    def _extract_time(query: str) -> Optional[time]:
        m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", query, flags=re.IGNORECASE)
        if not m:
            return None
        hour = int(m.group(1))
        minute = int(m.group(2) or "0")
        mer = m.group(3).lower()
        if hour < 1 or hour > 12 or minute > 59:
            return None
        if hour == 12:
            hour = 0
        if mer == "pm":
            hour += 12
        return time(hour=hour, minute=minute)

    @staticmethod
    def _parse_time(value: str) -> time:
        return datetime.strptime(re.sub(r"\s+", " ", value.strip()).upper(), "%I:%M %p").time()
