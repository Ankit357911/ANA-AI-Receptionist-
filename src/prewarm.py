"""Pre-warm ANA response & Wav2Lip video caches for top front-desk questions."""

from __future__ import annotations

import logging
import time

from src.config import settings
from src.receptionist import ReceptionistEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

COMMON_QUESTIONS = [
    "Tell me about Kantipur City College",
    "Who is the Principal of KCC?",
    "Who is the Vice Principal of KCC?",
    "Who is the Chairperson of KCC?",
    "What programs are offered at KCC?",
    "Tell me about BCA-IT program",
    "Compare BCA-IT and BIT programs",
    "What are the admission requirements for BCA-IT?",
    "What are the eligibility criteria for BIT?",
    "What are the facilities at KCC?",
    "What is the phone number and address of KCC?",
    "Who is the president of IT Club?",
    "Who is the president of Creators Club?",
    "What student services does KCC provide?",
]


def main() -> None:
    engine = ReceptionistEngine(settings)
    engine.rag.ensure_ready()
    engine.tts.preload()
    engine.avatar.preload()
    engine.llm.warmup()

    print(f"\nPre-warming {len(COMMON_QUESTIONS)} common KCC questions...")
    t_all = time.perf_counter()
    for idx, q in enumerate(COMMON_QUESTIONS, start=1):
        ans, meta = engine.answer_text(q, session_id=f"prewarm-{idx}")
        vid = engine.render_avatar_video(ans)
        print(
            f"[{idx:02d}/{len(COMMON_QUESTIONS)}] text={meta['text_elapsed_ms']}ms "
            f"tts={vid['tts_ms']}ms w2l={vid['wav2lip_ms']}ms cached={vid['cached']} | Q: {q}"
        )

    # Also pre-render morning/afternoon/evening greeting videos for instant startup greetings
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from src.schedule import time_aware_greeting

    tz = ZoneInfo(settings.timezone)
    for hour in (9, 14, 18):
        for greet_q in ("Namaste", "Hello"):
            g_ans = time_aware_greeting(greet_q, now=datetime(2026, 12, 9, hour, 0, tzinfo=tz))
            engine.render_avatar_video(g_ans)

    print(f"\nDone in {time.perf_counter() - t_all:.1f}s! Cached videos: {engine.avatar.status()['cached_videos']}")


if __name__ == "__main__":
    main()
