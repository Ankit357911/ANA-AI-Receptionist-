"""Time-aware temporary notice store for ANA (active / upcoming / expired lifecycle)."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

from src.config import Settings, settings
from src.schedule import get_kathmandu_now

logger = logging.getLogger(__name__)


def parse_iso_date(value: str, field_name: str = "date") -> date:
    raw = (value or "").strip()
    try:
        return date.fromisoformat(raw)
    except Exception as exc:
        raise ValueError(f"Invalid {field_name} '{value}'. Expected YYYY-MM-DD.") from exc


@dataclass
class Notice:
    id: str
    title: str
    text: str
    source_filename: str
    active_from: str  # YYYY-MM-DD (Asia/Kathmandu)
    expires_at: str   # YYYY-MM-DD (Asia/Kathmandu, inclusive)
    created_at: str
    updated_at: str

    def status_on(self, today: date) -> str:
        start = date.fromisoformat(self.active_from)
        end = date.fromisoformat(self.expires_at)
        if today < start:
            return "upcoming"
        if today > end:
            return "expired"
        return "active"

    def days_remaining_on(self, today: date) -> int:
        end = date.fromisoformat(self.expires_at)
        return (end - today).days

    def to_public_dict(self, today: date) -> Dict[str, object]:
        data = asdict(self)
        data["status"] = self.status_on(today)
        data["days_remaining"] = self.days_remaining_on(today)
        return data


class NoticeStore:
    """Thread-safe persistent JSON store for temporary college notices with Kathmandu date awareness."""

    def __init__(self, path: Optional[Path] = None, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.path = path or cfg.notices_path
        self._lock = threading.RLock()
        self._notices: Dict[str, Notice] = self._load()

    def _today(self, override: Optional[date] = None) -> date:
        return override or get_kathmandu_now(self.cfg).date()

    def _load(self) -> Dict[str, Notice]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("notices", []) if isinstance(raw, dict) else raw
            loaded: Dict[str, Notice] = {}
            for item in items:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                notice = Notice(
                    id=str(item["id"]),
                    title=str(item.get("title", "College Notice")).strip() or "College Notice",
                    text=str(item.get("text", "")).strip(),
                    source_filename=str(item.get("source_filename", "")).strip(),
                    active_from=str(item.get("active_from", "")),
                    expires_at=str(item.get("expires_at", "")),
                    created_at=str(item.get("created_at", "")),
                    updated_at=str(item.get("updated_at", "")),
                )
                # Validate dates so corrupted entries never crash retrieval
                parse_iso_date(notice.active_from, "active_from")
                parse_iso_date(notice.expires_at, "expires_at")
                loaded[notice.id] = notice
            return loaded
        except Exception:
            logger.warning("Could not parse notices store at %s; starting empty.", self.path, exc_info=True)
            return {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "notices": [asdict(n) for n in self._notices.values()],
        }
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)

    def raw_notices(self) -> List[Notice]:
        with self._lock:
            return list(self._notices.values())

    def get_notice(self, notice_id: str) -> Optional[Notice]:
        with self._lock:
            return self._notices.get(notice_id)

    def list_notices(
        self,
        status: Optional[str] = None,
        today: Optional[date] = None,
    ) -> List[Dict[str, object]]:
        cur_day = self._today(today)
        order = {"active": 0, "upcoming": 1, "expired": 2}
        with self._lock:
            items = [n.to_public_dict(cur_day) for n in self._notices.values()]
        if status:
            want = status.strip().lower()
            items = [it for it in items if it["status"] == want]
        items.sort(key=lambda it: (order.get(str(it["status"]), 9), str(it["updated_at"])), reverse=False)
        # Keep active/upcoming/expired grouped, newest updated first inside each group
        items.sort(key=lambda it: (order.get(str(it["status"]), 9), -self._iso_sort_key(str(it["updated_at"]))))
        return items

    @staticmethod
    def _iso_sort_key(ts: str) -> float:
        try:
            return datetime.fromisoformat(ts).timestamp()
        except Exception:
            return 0.0

    def active_notices(self, today: Optional[date] = None) -> List[Notice]:
        cur_day = self._today(today)
        with self._lock:
            return [n for n in self._notices.values() if n.status_on(cur_day) == "active"]

    def expired_notices(self, today: Optional[date] = None) -> List[Notice]:
        cur_day = self._today(today)
        with self._lock:
            return [n for n in self._notices.values() if n.status_on(cur_day) == "expired"]

    def counts(self, today: Optional[date] = None) -> Dict[str, int]:
        cur_day = self._today(today)
        counts = {"total": 0, "active": 0, "upcoming": 0, "expired": 0}
        with self._lock:
            for n in self._notices.values():
                counts["total"] += 1
                counts[n.status_on(cur_day)] += 1
        return counts

    def create_notice(
        self,
        title: str,
        text: str,
        active_from: Optional[str] = None,
        expires_at: Optional[str] = None,
        source_filename: str = "",
        today: Optional[date] = None,
    ) -> Notice:
        clean_title = " ".join((title or "").split()).strip()
        clean_text = (text or "").strip()
        if not clean_title:
            raise ValueError("Notice title cannot be empty.")
        if not clean_text:
            raise ValueError("Notice text cannot be empty.")

        cur_day = self._today(today)
        start_d = parse_iso_date(active_from, "active_from") if active_from else cur_day
        end_d = parse_iso_date(expires_at, "expires_at") if expires_at else (start_d + timedelta(days=7))
        if end_d < start_d:
            raise ValueError("Expiry date cannot be earlier than the active start date.")

        now_iso = get_kathmandu_now(self.cfg).isoformat(timespec="seconds")
        notice = Notice(
            id=f"ntc_{uuid4().hex[:8]}",
            title=clean_title,
            text=clean_text,
            source_filename=(source_filename or "").strip(),
            active_from=start_d.isoformat(),
            expires_at=end_d.isoformat(),
            created_at=now_iso,
            updated_at=now_iso,
        )
        with self._lock:
            self._notices[notice.id] = notice
            self._save()
        return notice

    def update_notice(
        self,
        notice_id: str,
        title: Optional[str] = None,
        text: Optional[str] = None,
        active_from: Optional[str] = None,
        expires_at: Optional[str] = None,
    ) -> Notice:
        with self._lock:
            existing = self._notices.get(notice_id)
            if not existing:
                raise KeyError(f"Notice '{notice_id}' not found.")

            new_title = " ".join((title if title is not None else existing.title).split()).strip()
            new_text = (text if text is not None else existing.text).strip()
            if not new_title:
                raise ValueError("Notice title cannot be empty.")
            if not new_text:
                raise ValueError("Notice text cannot be empty.")

            start_d = parse_iso_date(active_from, "active_from") if active_from is not None else date.fromisoformat(existing.active_from)
            end_d = parse_iso_date(expires_at, "expires_at") if expires_at is not None else date.fromisoformat(existing.expires_at)
            if end_d < start_d:
                raise ValueError("Expiry date cannot be earlier than the active start date.")

            updated = Notice(
                id=existing.id,
                title=new_title,
                text=new_text,
                source_filename=existing.source_filename,
                active_from=start_d.isoformat(),
                expires_at=end_d.isoformat(),
                created_at=existing.created_at,
                updated_at=get_kathmandu_now(self.cfg).isoformat(timespec="seconds"),
            )
            self._notices[notice_id] = updated
            self._save()
            return updated

    def expire_now(self, notice_id: str, today: Optional[date] = None) -> Notice:
        """Immediately expire a notice (sets expires_at to yesterday in Kathmandu time)."""
        cur_day = self._today(today)
        yesterday = cur_day - timedelta(days=1)
        with self._lock:
            existing = self._notices.get(notice_id)
            if not existing:
                raise KeyError(f"Notice '{notice_id}' not found.")
            start_d = date.fromisoformat(existing.active_from)
            if start_d > yesterday:
                start_d = yesterday
            updated = Notice(
                id=existing.id,
                title=existing.title,
                text=existing.text,
                source_filename=existing.source_filename,
                active_from=start_d.isoformat(),
                expires_at=yesterday.isoformat(),
                created_at=existing.created_at,
                updated_at=get_kathmandu_now(self.cfg).isoformat(timespec="seconds"),
            )
            self._notices[notice_id] = updated
            self._save()
            return updated

    def extend_notice(self, notice_id: str, days: int = 7, today: Optional[date] = None) -> Notice:
        """Extend a notice by N days (reactivating it from today if already expired)."""
        if days < 1 or days > 365:
            raise ValueError("Extension days must be between 1 and 365.")
        cur_day = self._today(today)
        with self._lock:
            existing = self._notices.get(notice_id)
            if not existing:
                raise KeyError(f"Notice '{notice_id}' not found.")
            current_end = date.fromisoformat(existing.expires_at)
            base_day = max(cur_day, current_end)
            new_end = base_day + timedelta(days=days)
            start_d = min(date.fromisoformat(existing.active_from), cur_day)
            updated = Notice(
                id=existing.id,
                title=existing.title,
                text=existing.text,
                source_filename=existing.source_filename,
                active_from=start_d.isoformat(),
                expires_at=new_end.isoformat(),
                created_at=existing.created_at,
                updated_at=get_kathmandu_now(self.cfg).isoformat(timespec="seconds"),
            )
            self._notices[notice_id] = updated
            self._save()
            return updated

    def delete_notice(self, notice_id: str) -> bool:
        with self._lock:
            if notice_id not in self._notices:
                return False
            del self._notices[notice_id]
            self._save()
            return True

    def build_active_notices_summary(self, today: Optional[date] = None) -> str:
        """Build a live context block listing ONLY currently active notices (never expired ones)."""
        cur_day = self._today(today)
        active = self.active_notices(cur_day)
        if not active:
            return (
                f"[LIVE COLLEGE NOTICES — {cur_day.strftime('%B %d, %Y')}]\n"
                "There are currently NO active notices published at Kantipur City College today. "
                "Do NOT mention any expired or past notices unless the visitor specifically asks about expired notices."
            )
        lines = [
            f"[LIVE ACTIVE COLLEGE NOTICES — Today is {cur_day.strftime('%B %d, %Y')}]",
            f"Currently active notices ({len(active)}):",
        ]
        for n in active:
            snippet = " ".join(n.text.split())
            if len(snippet) > 360:
                snippet = snippet[:360].rsplit(" ", 1)[0] + "..."
            lines.append(f"- {n.title} (Active {n.active_from} to {n.expires_at}): {snippet}")
        return "\n".join(lines)

    def build_expired_notices_summary(self, today: Optional[date] = None) -> str:
        """Build a context block of expired notices — ONLY injected when visitor explicitly asks about expired/old notices."""
        cur_day = self._today(today)
        expired = self.expired_notices(cur_day)
        if not expired:
            return (
                f"[EXPIRED COLLEGE NOTICES — Checked {cur_day.strftime('%B %d, %Y')}]\n"
                "There are no expired notices archived in the system."
            )
        lines = [
            f"[EXPIRED COLLEGE NOTICES — NO LONGER ACTIVE — Today is {cur_day.strftime('%B %d, %Y')}]",
            "IMPORTANT: Clearly tell the visitor that these notices have EXPIRED and are no longer active.",
        ]
        for n in expired:
            snippet = " ".join(n.text.split())
            if len(snippet) > 300:
                snippet = snippet[:300].rsplit(" ", 1)[0] + "..."
            lines.append(f"- [EXPIRED on {n.expires_at}] {n.title}: {snippet}")
        return "\n".join(lines)
