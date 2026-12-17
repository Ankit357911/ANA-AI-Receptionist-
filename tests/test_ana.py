"""Automated verification suite for ANA AI Receptionist v2."""

from __future__ import annotations

from datetime import date, datetime
import io
from pathlib import Path
import zipfile
from zoneinfo import ZoneInfo

from fastapi import HTTPException
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.cache import SafeResponseCache
from src.config import settings
from src.lexicon import NepaliLexicon
from src.llm import clean_spoken_text, trim_to_complete_sentences
from src.memory import SessionState
from src.notices import NoticeStore
from src.ocr import OCRService, suggest_notice_metadata
from src.rag import HybridRAGService
from src.receptionist import asks_about_expired_notice, is_general_notice_query, is_personal_trait_query
from src.schedule import ScheduleService, is_pure_greeting, time_aware_greeting
from src.server import _resolve_knowledge_path
from src.tts import prepare_text_for_speech


def test_nepali_lexicon_and_phonetic_repair():
    lex = NepaliLexicon.from_data_dir(settings.data_dir)
    assert len(lex.people) >= 80, f"Expected >=80 people, got {len(lex.people)}"

    cases = [
        ("who is raju cuttle", "Raju Kattel"),
        ("where is rubbish sir right now", "Ravi Sir"),
        ("tell me about prahlad carky", "Pralhad Karki"),
        ("who is banu bakta nirola", "Bhanu Bhakta Niroula"),
        ("tell me about pca course in cantipur city college", "BCA-IT"),
        ("who is subas rajkarnikar", "Subash Rajkarnikar"),
        ("tell me about rabi sresta", "Rabi Shrestha"),
        ("where is put a lease a duck campus", "Putalisadak"),
    ]
    for raw, expected in cases:
        fixed, _ = lex.repair_transcript(raw)
        assert expected in fixed, f"Expected {expected!r} in {fixed!r} (from {raw!r})"

    # Ensure already-correct multi-word names never duplicate!
    exact_fixed, _ = lex.repair_transcript("Tell me about Bhanu Bhakta Niroula and Pralhad Karki.")
    assert exact_fixed == "Tell me about Bhanu Bhakta Niroula and Pralhad Karki.", exact_fixed

    # Ensure random standalone first-name mishearings don't pull KCC clubs, while real inquiries still work
    assert lex.find_mentioned_people("Bina Frank Sinatra.") == []
    assert "Bina Ghale" in lex.find_mentioned_people("Who is Bina in IT Club?")
    assert "Raju Kattel" in lex.find_mentioned_people("What is Raju's doing right now?")


def test_time_awareness_and_schedule():
    tz = ZoneInfo("Asia/Kathmandu")
    sched = ScheduleService()
    assert is_pure_greeting("Namaste")
    assert "morning" in time_aware_greeting("Hello", datetime(2026, 12, 9, 9, 0, tzinfo=tz)).lower()
    assert "afternoon" in time_aware_greeting("Hello", datetime(2026, 12, 9, 14, 0, tzinfo=tz)).lower()
    assert "evening" in time_aware_greeting("Hello", datetime(2026, 12, 9, 18, 30, tzinfo=tz)).lower()

    assert sched.is_schedule_query("Where is Ravi Sir right now?")
    ans_python = sched.answer_query("Where is Ravi Sir right now?", now=datetime(2026, 12, 9, 9, 0, tzinfo=tz))
    assert "Python Programming" in ans_python, ans_python

    ans_2pm = sched.answer_query("What class does Ravi Sir have at 2 PM?")
    assert "Flutter Development" in ans_2pm, ans_2pm

    ans_next = sched.answer_query("What is Ravi Sir's next class?", now=datetime(2026, 12, 9, 9, 0, tzinfo=tz))
    assert "Web Development" in ans_next, ans_next

    # Verify action verb prefix ("Access Ravi Sir schedule") doesn't corrupt teacher extraction
    ans_access = sched.answer_query("Access Ravi Sir schedule.", now=datetime(2026, 12, 9, 9, 50, tzinfo=tz))
    assert "6:00 AM" in ans_access and "Web Development" in ans_access, ans_access

    # Verify person_override ("Raju Kattel") does not fall back to Ravi Sir
    ans_raju = sched.answer_query("What is he doing right now?", now=datetime(2026, 12, 9, 9, 50, tzinfo=tz), person_override="Raju Kattel")
    assert "Raju Kattel" in ans_raju and "Ravi Sir" not in ans_raju, ans_raju


def test_conversation_memory_and_followups():
    s = SessionState(session_id="test")
    s.add_turn("Tell me about BCA-IT program", "BCA-IT is a 4-year 8-semester program at KCC.", entities=["BCA-IT"])
    assert s.is_follow_up("What are its admission requirements?")
    expanded = s.expand_query_for_retrieval("What are its admission requirements?")
    assert "BCA-IT" in expanded, expanded

    # Verify switching person updates last_person cleanly ("Ravi Sir" -> "Raju Kattel" -> "he")
    s.add_turn("What is Ravi Sir doing right now?", "Ravi Sir is in Web Development.", people=["Ravi Sir"])
    assert s.resolve_person_reference("What is he doing?") == "Ravi Sir"
    s.add_turn("What about Raju Sir?", "Raju Kattel is the Principal of KCC.", people=["Raju Kattel"])
    assert s.resolve_person_reference("What is he doing right now?") == "Raju Kattel"

    # Verify sliding window compacts oldest turns into summary without losing context
    for i in range(8):
        s.add_turn(f"Question {i}", f"Answer {i}", max_messages=6, max_summary_chars=300)
    assert len(s.messages) == 6
    assert len(s.summary) > 0 and len(s.summary) <= 300


def test_safe_cache_never_traps_refusals_or_followups(tmp_path: Path = Path("storage/_test_cache.json")):
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        c = SafeResponseCache(path=tmp_path)
        c.put("Who is the Principal?", "I don't know from the document.")
        assert c.get("Who is the Principal?") is None
        c.put("Where is Ravi Sir right now?", "Right now he is teaching Python.")
        assert c.get("Where is Ravi Sir right now?") is None
        c.put("Who is the Principal of KCC?", "Raju Kattel is the Principal of Kantipur City College.")
        assert c.get("Who is the Principal of KCC?") is not None
        assert c.get("Who is the Principal of KCC?", is_follow_up=True) is None
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_clean_sentence_trimming():
    long_text = (
        "Kantipur City College is located in Putalisadak, Kathmandu. "
        "It offers undergraduate programs including BCA-IT, BIT, BBA, BBS, and BASW. "
        "Students benefit from practical labs, industry projects, and career counseling services across all semesters. "
        "This extra fourth sentence pushes the total well beyond the maximum spoken character cap."
    )
    trimmed = trim_to_complete_sentences(long_text, max_chars=240)
    assert trimmed.endswith("."), trimmed
    assert "This extra fourth" not in trimmed
    assert clean_spoken_text("**Hello** [KCC](https://kcc.edu.np) <think>secret</think>") == "Hello KCC"


def test_hybrid_rag_retrieval():
    rag = HybridRAGService()
    rag.ensure_ready()
    for q, must_contain in [
        ("Who is the Principal of KCC?", "Raju Kattel"),
        ("What are the names of the teachers in Kantipur City College?", "Raju Kattel"),
        ("Who is Er. Rabi Shrestha?", "Rabi Shrestha"),
        ("Who is Er. Ravi Khanal?", "Ravi Khanal"),
        ("Who is the president of Creators Club?", "Aadarsha Humagain"),
        ("What is the phone number of KCC?", "986-0352875"),
    ]:
        hits = rag.retrieve(q, top_k=3)
        joined = "\n".join(h.chunk.text for h in hits)
        assert must_contain in joined, f"Missing {must_contain!r} for query {q!r}"

    # Verify irrelevant casual remarks & off-topic quotes don't return random college chunks
    for off_topic in [
        "That is great.",
        "I heard it.",
        "Yes, you have, goddammit.",
        "I'm out of order, you're out of order.",
        "For what is a man, what has he got, if not himself, then he has not.",
    ]:
        assert rag.retrieve(off_topic) == [], f"Unexpected RAG hit for off-topic: {off_topic!r}"


def test_personal_trait_guardrail():
    for q in [
        "Can you guess about my gender please?",
        "I am asking you to guess my gender.",
        "Can you see me?",
        "How old do I look?",
        "Am I a boy or a girl?",
    ]:
        assert is_personal_trait_query(q), f"Guardrail missed: {q!r}"
    # Real SDSN club question must NOT be blocked!
    assert not is_personal_trait_query("Who is the Gender Justice Lead of SDSN club?")


def test_ocr_and_date_suggestion():
    lines = [
        "KANTIPUR CITY COLLEGE",
        "NOTICE",
        "Subject: Winter Hackathon Registration 2026",
        "The KCC Winter Hackathon will take place in the Seminar Hall.",
        "Registration deadline is valid until December 18, 2026.",
    ]
    # 1. PNG OCR
    img = Image.new("RGB", (980, 420), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    y = 35
    for ln in lines:
        draw.text((40, y), ln, fill=(15, 23, 42), font=font)
        y += 50
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")

    ocr = OCRService()
    res_png = ocr.extract_document(png_buf.getvalue(), "hackathon.png")
    assert res_png["method"] == "rapidocr"
    assert "Hackathon" in res_png["text"], res_png["text"]
    assert res_png["suggested_expires_at"] == "2026-12-18", res_png

    # 2. Digital PDF (1 page)
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    for ln in lines:
        page.insert_text((50, y), ln, fontsize=13)
        y += 24
    pdf_bytes = doc.tobytes()
    doc.close()

    res_pdf = ocr.extract_document(pdf_bytes, "hackathon.pdf")
    assert res_pdf["method"] == "pymupdf"
    assert res_pdf["pages"] == 1
    assert "Winter Hackathon Registration 2026" in res_pdf["suggested_title"]

    # 3. DOCX extraction (paragraphs + table)
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            "<w:p><w:r><w:t>KANTIPUR CITY COLLEGE</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Subject: Semester Exam Form Notice</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Exam form submission deadline is valid until December 20, 2026.</w:t></w:r></w:p>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>BCA-IT</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>Room 104</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
            "</w:body></w:document>",
        )
    res_docx = ocr.extract_document(docx_buf.getvalue(), "exam_notice.docx")
    assert res_docx["method"] == "docx", res_docx
    assert "Semester Exam Form Notice" in res_docx["suggested_title"], res_docx
    assert res_docx["suggested_expires_at"] == "2026-12-20", res_docx
    assert "BCA-IT | Room 104" in res_docx["text"], res_docx

    # 4. Over-limit PDF (>3 pages) must be rejected cleanly
    big_doc = pymupdf.open()
    for i in range(4):
        p = big_doc.new_page()
        p.insert_text((50, 50), f"Page {i + 1} content text here for testing.")
    big_bytes = big_doc.tobytes()
    big_doc.close()
    try:
        ocr.extract_document(big_bytes, "too_big.pdf")
        assert False, "Expected ValueError for >3 page PDF"
    except ValueError as exc:
        assert "pages" in str(exc).lower()

    # 4. Date suggestion fallback when no date present
    meta = suggest_notice_metadata("Library will stay open late this week.", "library.png", today=date(2026, 12, 9))
    assert meta["active_from"] == "2026-12-09"
    assert meta["expires_at"] == "2026-12-16"


def test_time_aware_notices_and_rag_expiry():
    tmp_notices = Path("storage/_test_notices.json")
    if tmp_notices.exists():
        tmp_notices.unlink()
    try:
        today = date(2026, 12, 9)
        store = NoticeStore(path=tmp_notices)
        n_active = store.create_notice(
            title="KCC Quantum Robotics Workshop",
            text="The KCC Quantum Robotics Workshop will be held in Lab 3 on December 14, 2026.",
            active_from="2026-12-09",
            expires_at="2026-12-15",
            today=today,
        )
        n_expired = store.create_notice(
            title="Monsoon Photography Contest",
            text="Monsoon Photography Contest submissions closed on November 20, 2026.",
            active_from="2026-11-01",
            expires_at="2026-11-20",
            today=today,
        )
        assert store.counts(today) == {"total": 2, "active": 1, "upcoming": 0, "expired": 1}

        # Active summary must NEVER mention expired notice
        active_sum = store.build_active_notices_summary(today)
        assert "Quantum Robotics Workshop" in active_sum
        assert "Monsoon Photography Contest" not in active_sum

        # Unified Hybrid RAG must surface active notice & strictly hide expired notice unless asked
        rag = HybridRAGService(notice_store=store)
        rag.rebuild_index()

        hits_active = rag.retrieve("When is the Quantum Robotics Workshop?", top_k=3, today=today)
        assert any("[ACTIVE NOTICE" in h.chunk.text and "Lab 3" in h.chunk.text for h in hits_active), hits_active

        hits_expired_hidden = rag.retrieve("Monsoon Photography Contest", top_k=5, include_expired_notices=False, today=today)
        assert not any("Monsoon Photography Contest" in h.chunk.text for h in hits_expired_hidden), hits_expired_hidden

        hits_expired_asked = rag.retrieve("Monsoon Photography Contest", top_k=5, include_expired_notices=True, today=today)
        assert any("[EXPIRED NOTICE" in h.chunk.text and "Monsoon Photography Contest" in h.chunk.text for h in hits_expired_asked), hits_expired_asked

        # Expire Now immediately hides the previously active notice!
        store.expire_now(n_active.id, today=today)
        rag.rebuild_index()
        assert store.counts(today)["active"] == 0
        hits_after_expire = rag.retrieve("When is the Quantum Robotics Workshop?", top_k=5, include_expired_notices=False, today=today)
        assert not any("Quantum Robotics Workshop" in h.chunk.text for h in hits_after_expire), hits_after_expire

        # Extend reactivates it
        store.extend_notice(n_active.id, days=7, today=today)
        assert store.get_notice(n_active.id).status_on(today) == "active"

        # Notice queries must never be cached in SafeResponseCache
        assert not SafeResponseCache.is_eligible_query("Are there any new notices today?")
        assert not SafeResponseCache.is_eligible_query("Tell me about expired notices")
    finally:
        if tmp_notices.exists():
            tmp_notices.unlink()
        # Restore normal RAG index without test notices
        HybridRAGService().rebuild_index()


def test_notice_intent_routing_and_path_safety():
    assert is_general_notice_query("Are there any new notices today?")
    assert is_general_notice_query("What are the latest announcements?")
    assert not is_general_notice_query("Who is the Principal of KCC?")

    assert asks_about_expired_notice("Tell me about the expired hackathon notice")
    assert asks_about_expired_notice("Are there any old notices?")
    assert not asks_about_expired_notice("Are there any new notices?")

    # Knowledge path traversal & unsafe extension checks
    for bad in ["../secret.txt", "..\\main.py", "sub/file.txt", "script.py", ".env"]:
        try:
            _resolve_knowledge_path(bad)
            assert False, f"Expected HTTPException for unsafe filename {bad!r}"
        except HTTPException as exc:
            assert exc.status_code == 400
    good = _resolve_knowledge_path("schedule.txt")
    assert good.name == "schedule.txt"


def test_tts_pronunciation_rules():
    greeting = prepare_text_for_speech("Namaste! Welcome to Kantipur City College. I am ANA, how may I assist you today?")
    assert "I am Anna," in greeting, greeting
    assert "ANA" not in greeting, greeting

    possessive = prepare_text_for_speech("ANA's front desk and Ana.")
    assert possessive == "Anna's front desk and Anna.", possessive

    untouched = prepare_text_for_speech("Management analysis at KCC.")
    assert untouched == "Management analysis at K C C.", untouched


if __name__ == "__main__":
    test_nepali_lexicon_and_phonetic_repair()
    test_time_awareness_and_schedule()
    test_conversation_memory_and_followups()
    test_safe_cache_never_traps_refusals_or_followups()
    test_clean_sentence_trimming()
    test_hybrid_rag_retrieval()
    test_personal_trait_guardrail()
    test_ocr_and_date_suggestion()
    test_time_aware_notices_and_rag_expiry()
    test_notice_intent_routing_and_path_safety()
    test_tts_pronunciation_rules()
    print("ALL TESTS PASSED!")
