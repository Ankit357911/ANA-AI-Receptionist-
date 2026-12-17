"""Offline English OCR & 1-3 page PDF text extraction (RapidOCR CPU ONNX + PyMuPDF)."""

from __future__ import annotations

import io
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import Settings, settings
from src.schedule import get_kathmandu_now

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_DOC_EXTS = SUPPORTED_IMAGE_EXTS | {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

BOILERPLATE_TITLE_PATTERNS = (
    r"^kantipur\s+city\s+college\b",
    r"^putalisadak\b",
    r"^kathmandu\b",
    r"^(?:urgent\s+|important\s+|public\s+|general\s+)?notice\s*:?$",
    r"^date\s*[:\-]",
    r"^ref\.?\s*(?:no\.?)?\s*[:\-]",
    r"^to\s+whom\s+it\s+may\s+concern",
    r"^affiliated\s+to\b",
)

EXPIRY_CUE_RE = re.compile(
    r"\b(valid\s+(?:until|till|up\s*to|through)|expires?(?:\s+on)?|deadline|last\s+date|"
    r"submission\s+date|register\s+by|apply\s+by|until|till|closing\s+date|ends?\s+on|to)\b",
    re.IGNORECASE,
)


def _group_ocr_lines(result: Optional[List]) -> str:
    """Reconstruct clean reading-order lines from RapidOCR bounding boxes."""
    if not result:
        return ""

    items: List[Tuple[float, float, float, str]] = []
    for entry in result:
        if not entry or len(entry) < 2:
            continue
        box, text = entry[0], str(entry[1]).strip()
        if not text:
            continue
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            y_center = (min(ys) + max(ys)) / 2.0
            height = max(10.0, max(ys) - min(ys))
            x_left = min(xs)
        except Exception:
            y_center, height, x_left = 0.0, 14.0, 0.0
        items.append((y_center, x_left, height, text))

    if not items:
        return ""

    items.sort(key=lambda t: (t[0], t[1]))
    lines: List[List[Tuple[float, float, float, str]]] = []
    for item in items:
        y_c, x_l, h, _ = item
        if not lines:
            lines.append([item])
            continue
        prev_line = lines[-1]
        prev_y = sum(t[0] for t in prev_line) / len(prev_line)
        avg_h = sum(t[2] for t in prev_line) / len(prev_line)
        if abs(y_c - prev_y) <= max(avg_h, h) * 0.55:
            prev_line.append(item)
        else:
            lines.append([item])

    output_lines: List[str] = []
    for line in lines:
        line.sort(key=lambda t: t[1])
        joined = " ".join(t[3] for t in line).strip()
        joined = re.sub(r"\s+", " ", joined)
        if joined:
            output_lines.append(joined)
    return "\n".join(output_lines)


def _decode_image_rgb(file_bytes: bytes) -> np.ndarray:
    """Decode PNG/JPG/WEBP/BMP bytes into an OpenCV BGR array, downscaling huge photos safely."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        # Fallback to Pillow for formats cv2 may skip
        from PIL import Image

        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    if img is None or img.size == 0:
        raise ValueError("Could not decode image file. Please upload a clear PNG, JPG, or WEBP image.")

    h, w = img.shape[:2]
    max_side = 2200
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _extract_dates_from_text(text: str, today: date) -> List[Tuple[date, bool]]:
    """Return list of (parsed_date, has_expiry_cue_on_line) from English notice text."""
    found: List[Tuple[date, bool]] = []
    month_pat = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))

    iso_re = re.compile(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
    mdy_word_re = re.compile(
        rf"\b({month_pat})\.?\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:,|\s)+\s*(20\d{{2}})?\b",
        re.IGNORECASE,
    )
    dmy_word_re = re.compile(
        rf"\b(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+(?:of\s+)?({month_pat})\.?(?:,|\s)+\s*(20\d{{2}})?\b",
        re.IGNORECASE,
    )
    slash_re = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[/-](0?[1-9]|[12]\d|3[01])[/-](20\d{2})\b")

    def _safe_date(y: int, m: int, d: int) -> Optional[date]:
        try:
            return date(y, m, d)
        except ValueError:
            return None

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        is_cue = bool(EXPIRY_CUE_RE.search(line))

        for m in iso_re.finditer(line):
            dt = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if dt:
                found.append((dt, is_cue))

        for m in mdy_word_re.finditer(line):
            mon = MONTH_MAP.get(m.group(1).lower())
            day = int(m.group(2))
            year = int(m.group(3)) if m.group(3) else today.year
            if mon:
                dt = _safe_date(year, mon, day)
                if dt:
                    if not m.group(3) and dt < today - timedelta(days=30):
                        dt_next = _safe_date(year + 1, mon, day)
                        if dt_next:
                            dt = dt_next
                    found.append((dt, is_cue))

        for m in dmy_word_re.finditer(line):
            day = int(m.group(1))
            mon = MONTH_MAP.get(m.group(2).lower())
            year = int(m.group(3)) if m.group(3) else today.year
            if mon:
                dt = _safe_date(year, mon, day)
                if dt:
                    if not m.group(3) and dt < today - timedelta(days=30):
                        dt_next = _safe_date(year + 1, mon, day)
                        if dt_next:
                            dt = dt_next
                    found.append((dt, is_cue))

        for m in slash_re.finditer(line):
            a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            # Disambiguate DD/MM/YYYY vs MM/DD/YYYY (Nepal commonly uses DD/MM/YYYY if a > 12)
            if a > 12 and b <= 12:
                dt = _safe_date(y, b, a)
            elif b > 12 and a <= 12:
                dt = _safe_date(y, a, b)
            else:
                dt = _safe_date(y, b, a) or _safe_date(y, a, b)
            if dt:
                found.append((dt, is_cue))

        low = line.lower()
        if "day after tomorrow" in low:
            found.append((today + timedelta(days=2), True))
        elif "tomorrow" in low:
            found.append((today + timedelta(days=1), True))

    return found


def suggest_notice_metadata(
    text: str,
    filename: str = "",
    today: Optional[date] = None,
) -> Dict[str, str]:
    """Infer a clean notice title, active_from date, and expires_at date from extracted text."""
    cur_day = today or get_kathmandu_now(settings).date()
    lines = [" ".join(ln.split()).strip() for ln in (text or "").splitlines() if ln.strip()]

    # 1. Title extraction
    suggested_title = ""
    for ln in lines[:10]:
        sub_m = re.match(r"^(?:subject|re|topic|title)\s*[:\-]\s*(.+)$", ln, flags=re.IGNORECASE)
        if sub_m and len(sub_m.group(1).strip()) >= 4:
            suggested_title = sub_m.group(1).strip()
            break

    if not suggested_title:
        for ln in lines[:8]:
            low = ln.lower()
            if len(ln) < 5 or len(ln) > 110:
                continue
            if any(re.search(pat, low) for pat in BOILERPLATE_TITLE_PATTERNS):
                continue
            suggested_title = ln
            break

    if not suggested_title:
        stem = Path(filename or "College Notice").stem
        suggested_title = re.sub(r"[_\-]+", " ", stem).strip().title() or "College Notice"

    if len(suggested_title) > 95:
        suggested_title = suggested_title[:95].rsplit(" ", 1)[0].strip()

    # 2. Active & expiry date inference
    dates = _extract_dates_from_text(text, cur_day)
    cue_future = sorted({d for d, is_cue in dates if is_cue and d >= cur_day})
    any_future = sorted({d for d, _ in dates if d >= cur_day})

    active_from = cur_day
    if cue_future:
        expires_at = cue_future[-1]
    elif any_future:
        expires_at = any_future[-1]
    else:
        expires_at = cur_day + timedelta(days=7)

    # Guard against absurdly distant dates (e.g. a phone number/year typo)
    if (expires_at - cur_day).days > 365:
        expires_at = cur_day + timedelta(days=7)

    return {
        "title": suggested_title,
        "active_from": active_from.isoformat(),
        "expires_at": expires_at.isoformat(),
    }


class OCRService:
    """Lazy-loaded CPU RapidOCR + PyMuPDF extractor (uses 0 MB GPU VRAM)."""

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            kwargs: Dict[str, object] = {
                "use_cls": False,
                "intra_op_num_threads": 6,
                "inter_op_num_threads": 2,
            }
            if self.cfg.ocr_en_rec_model.exists():
                kwargs["rec_model_path"] = str(self.cfg.ocr_en_rec_model)
                logger.info("Lazy-loading RapidOCR English ONNX model on CPU (0 MB GPU VRAM)...")
            else:
                logger.info("Lazy-loading bundled RapidOCR ONNX model on CPU (0 MB GPU VRAM)...")
            self._ocr = RapidOCR(**kwargs)
        return self._ocr

    def _run_ocr_on_image(self, bgr_img: np.ndarray) -> str:
        with self._lock:
            ocr = self._get_ocr()
            result, _ = ocr(bgr_img)
        return _group_ocr_lines(result)

    def extract_document(
        self,
        file_bytes: bytes,
        filename: str,
        max_pages: Optional[int] = None,
    ) -> Dict[str, object]:
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("File is too large. Please upload a notice or PDF under 15 MB.")

        ext = Path(filename or "").suffix.lower()
        if ext not in SUPPORTED_DOC_EXTS:
            raise ValueError(
                f"Unsupported file type '{ext or 'unknown'}'. "
                "Please upload a PNG, JPG, WEBP, PDF (1-3 pages), DOCX, or TXT file."
            )

        page_limit = max_pages or self.cfg.ocr_max_pages
        t0 = time.perf_counter()

        if ext == ".txt":
            text = file_bytes.decode("utf-8", errors="ignore").strip()
            pages = 1
            method = "text"
        elif ext == ".docx":
            text, pages = self._extract_docx(file_bytes)
            method = "docx"
        elif ext == ".pdf":
            text, pages, method = self._extract_pdf(file_bytes, page_limit)
        else:
            img = _decode_image_rgb(file_bytes)
            text = self._run_ocr_on_image(img)
            pages = 1
            method = "rapidocr"

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        text = text.strip()
        if not text:
            raise ValueError("No readable English text could be extracted from this file.")

        meta = suggest_notice_metadata(text, filename=filename)
        return {
            "text": text,
            "pages": pages,
            "method": method,
            "elapsed_ms": elapsed_ms,
            "char_count": len(text),
            "suggested_title": meta["title"],
            "suggested_active_from": meta["active_from"],
            "suggested_expires_at": meta["expires_at"],
            "source_filename": Path(filename or "notice").name,
        }

    def _extract_docx(self, file_bytes: bytes) -> Tuple[str, int]:
        """Extract clean paragraphs and table rows from a .docx archive with zero extra dependencies."""
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValueError("Invalid DOCX file (missing word/document.xml).")
                xml_bytes = zf.read("word/document.xml")
        except zipfile.BadZipFile as exc:
            raise ValueError("Could not read DOCX file. Ensure it is a valid .docx Word document.") from exc

        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise ValueError("Could not parse DOCX document XML.") from exc

        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        body = root.find("w:body", ns)
        if body is None:
            return "", 1

        def _para_text(p_elem: ET.Element) -> str:
            parts: List[str] = []
            for node in p_elem.iter():
                tag = node.tag.rsplit("}", 1)[-1]
                if tag == "t" and node.text:
                    parts.append(node.text)
                elif tag == "tab":
                    parts.append(" ")
                elif tag in {"br", "cr"}:
                    parts.append("\n")
            return re.sub(r"[ \t]+", " ", "".join(parts)).strip()

        lines: List[str] = []
        for child in body:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                txt = _para_text(child)
                if txt:
                    lines.append(txt)
            elif tag == "tbl":
                for row in child.findall(".//w:tr", ns):
                    cells: List[str] = []
                    for cell in row.findall("./w:tc", ns):
                        c_parts = [_para_text(p) for p in cell.findall(".//w:p", ns)]
                        c_txt = " ".join(p for p in c_parts if p).strip()
                        if c_txt:
                            cells.append(c_txt)
                    if cells:
                        lines.append(" | ".join(cells))

        full_text = "\n".join(lines).strip()
        # Estimate rough page count (~2400 chars/page) and cap very large Word docs cleanly
        est_pages = max(1, (len(full_text) + 2399) // 2400)
        if est_pages > max(self.cfg.ocr_max_pages, 5):
            raise ValueError(
                f"DOCX notice is too long (~{est_pages} pages). Temporary notices support short 1-3 page documents."
            )
        return full_text, est_pages

    def _extract_pdf(self, file_bytes: bytes, max_pages: int) -> Tuple[str, int, str]:
        import pymupdf as fitz

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError("Could not open PDF file. Ensure it is a valid, unencrypted PDF.") from exc

        try:
            page_count = len(doc)
            if page_count == 0:
                raise ValueError("PDF has no pages.")
            if page_count > max_pages:
                raise ValueError(
                    f"PDF has {page_count} pages. Temporary notices support up to {max_pages} pages for fast processing."
                )

            page_texts: List[str] = []
            used_pymupdf = False
            used_ocr = False

            for idx in range(page_count):
                page = doc[idx]
                direct_text = (page.get_text("text") or "").strip()
                if len(direct_text) >= 40:
                    used_pymupdf = True
                    page_texts.append(direct_text)
                else:
                    # Scanned / image-only PDF page -> render at 2.0x (~144-200 DPI) & run RapidOCR
                    used_ocr = True
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ocr_text = self._run_ocr_on_image(bgr)
                    if ocr_text:
                        page_texts.append(ocr_text)

            if used_pymupdf and used_ocr:
                method = "hybrid"
            elif used_ocr:
                method = "rapidocr"
            else:
                method = "pymupdf"

            return "\n\n".join(page_texts).strip(), page_count, method
        finally:
            doc.close()

    def status(self) -> Dict[str, object]:
        return {
            "engine": "rapidocr-onnxruntime + pymupdf + docx",
            "device": "cpu",
            "vram_mb": 0,
            "loaded": self._ocr is not None,
            "max_pages": self.cfg.ocr_max_pages,
        }
