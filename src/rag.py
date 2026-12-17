"""Unified Hybrid RAG engine (BM25 + Nepali phonetic tokens + FAISS dense search + RRF)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import Settings, settings
from src.lexicon import NepaliLexicon, phonetic_tokenize
from src.notices import Notice, NoticeStore
from src.schedule import get_kathmandu_now

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

logger = logging.getLogger(__name__)

RAG_SCHEMA_VERSION = 4

BM25_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "me", "my", "you", "your", "we", "our", "they", "them", "their",
    "he", "him", "his", "himself", "she", "her", "herself", "it", "its", "itself",
    "this", "that", "these", "those", "there", "here", "then", "now", "out",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "about",
    "and", "or", "but", "if", "so", "not", "no", "yes", "ok", "okay", "sure", "well",
    "very", "really", "just", "also", "too", "please", "thanks", "thank", "hi", "hey", "hello",
    "do", "does", "did", "done", "have", "has", "had", "got", "get", "can", "could", "would", "should",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "man", "order", "good", "great", "nice", "damn", "goddammit",
}

# Clean human-readable titles for messy legacy filenames in data/
SOURCE_DISPLAY_TITLES: Dict[str, str] = {
    "collage team": "KCC Faculty, Leadership & Team Directory",
    "Collage_info": "KCC Undergraduate Programs Full Guide (BCA-IT, BIT, BBA, BE Computer)",
    "cirricular": "KCC Co-Curricular & Extracurricular Activities",
    "IT club": "KCC IT Club Members",
    "creators club": "KCC Creators Club Members",
    "sdsn club": "KCC SDSN Club Members",
    "sqc": "KCC Student Quality Circle (SQC) Members",
    "research Committee": "KCC Research Management Committee (RMC) Members",
    "student services": "KCC Student Services & Counseling",
    "departments": "KCC Departments, Cells & International Affairs",
    "schedule": "Teacher Daily Teaching Schedule",
}


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    title: str
    section: str
    text: str
    kind: str = "permanent"  # "permanent" | "notice"
    notice_id: Optional[str] = None
    active_from: Optional[str] = None
    expires_at: Optional[str] = None


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


def _pretty_title(stem: str) -> str:
    if stem in SOURCE_DISPLAY_TITLES:
        return SOURCE_DISPLAY_TITLES[stem]
    return stem.replace("_", " ").strip()


def _data_fingerprint(data_dir: Path, notices_path: Optional[Path] = None) -> str:
    h = hashlib.sha256()
    for path in sorted(data_dir.glob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            stat = path.stat()
            h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}|".encode("utf-8"))
    if notices_path is not None and notices_path.exists():
        h.update(b"NOTICES:")
        h.update(notices_path.read_bytes())
    else:
        h.update(b"NOTICES:EMPTY")
    return h.hexdigest()[:16]


def _chunk_directory_file(stem: str, title: str, text: str) -> List[DocumentChunk]:
    """Chunk faculty/team directory keeping each person's complete profile intact."""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    # Merge orphan single-line duplicate headings (like duplicate 'Kiran Khanal')
    blocks: List[str] = []
    for block in raw_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        deduped_lines: List[str] = []
        for ln in lines:
            if not deduped_lines or deduped_lines[-1].lower() != ln.lower():
                deduped_lines.append(ln)
        blocks.append(" | ".join(deduped_lines))

    chunks: List[DocumentChunk] = []

    # Auto-generated Teachers & Faculty Overview chunk so general queries like
    # "What are the names of the teachers in Kantipur City College?" always retrieve real names.
    key_people = [b.split(" | ")[0] for b in blocks if b]
    if key_people:
        overview = (
            f"[{title} — Teachers, Faculty & Leadership Names]\n"
            f"Kantipur City College (KCC) has {len(key_people)} listed teachers, faculty members, and academic leaders. "
            f"Key teachers and leadership include: {', '.join(key_people[:18])}, and more faculty across "
            f"the School of Science & Technology, School of Engineering, School of Management, and Mass Communication."
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{stem}#overview",
                source=stem,
                title=title,
                section="Teachers & Faculty Overview",
                text=overview,
            )
        )

    # Group 3 people per chunk with 1-person overlap so role + person searches always succeed
    group_size = 3
    step = 2
    idx = 0
    cid = 0
    while idx < len(blocks):
        group = blocks[idx : idx + group_size]
        body = "\n".join(f"- {entry}" for entry in group)
        content = f"[{title}]\n{body}"
        chunks.append(
            DocumentChunk(
                chunk_id=f"{stem}#{cid}",
                source=stem,
                title=title,
                section="Directory",
                text=content,
            )
        )
        cid += 1
        if idx + group_size >= len(blocks):
            break
        idx += step
    return chunks


def _chunk_structured_text(stem: str, title: str, text: str, max_chars: int, overlap: int) -> List[DocumentChunk]:
    """Split markdown / section-delimited docs on headings while prepending title & section."""
    # Normalize line endings and strip repeated decorative === / --- dividers
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    # Small club / summary files fit cleanly in a single chunk without losing context!
    if len(text) <= max_chars + 250:
        return [
            DocumentChunk(
                chunk_id=f"{stem}#0",
                source=stem,
                title=title,
                section=title,
                text=f"[{title}]\n{text}",
            )
        ]

    # Split into logical sections by markdown headers (##), === banners, or numbered dept headers
    section_re = re.compile(
        r"(?=^#{1,3}\s+.+$|^={5,}\n.+\n={5,}$|^\d+-[A-Z].+$)",
        re.MULTILINE,
    )
    raw_sections = [s.strip() for s in section_re.split(text) if s.strip()]
    if not raw_sections:
        raw_sections = [text]

    chunks: List[DocumentChunk] = []
    seen_bodies = set()
    cid = 0

    for sec in raw_sections:
        lines = [ln.strip() for ln in sec.splitlines() if ln.strip() and not set(ln.strip()) <= {"=", "-"}]
        if not lines:
            continue
        sec_heading = re.sub(r"^#{1,3}\s*", "", lines[0]).strip()
        sec_body = "\n".join(lines)

        # Deduplicate accidentally repeated sections (e.g. duplicate section in departments.txt)
        body_sig = re.sub(r"^\d+-\s*", "", sec_body.lower())
        if body_sig in seen_bodies:
            continue
        seen_bodies.add(body_sig)

        prefix = f"[{title} — {sec_heading}]\n"
        if len(sec_body) <= max_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{stem}#{cid}",
                    source=stem,
                    title=title,
                    section=sec_heading,
                    text=prefix + sec_body,
                )
            )
            cid += 1
        else:
            # Subdivide long section along line/sentence boundaries with overlap
            start = 0
            while start < len(sec_body):
                end = min(len(sec_body), start + max_chars)
                if end < len(sec_body):
                    cut = sec_body.rfind("\n", start + max_chars // 2, end)
                    if cut == -1:
                        cut = sec_body.rfind(". ", start + max_chars // 2, end)
                    if cut != -1:
                        end = cut + 1
                piece = sec_body[start:end].strip()
                if piece:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{stem}#{cid}",
                            source=stem,
                            title=title,
                            section=sec_heading,
                            text=prefix + piece,
                        )
                    )
                    cid += 1
                if end >= len(sec_body):
                    break
                start = max(start + 1, end - overlap)

    return chunks


def build_chunks_from_data(data_dir: Path, chunk_size: int = 580, overlap: int = 90) -> List[DocumentChunk]:
    """Read all supported files in data/ and return context-enriched chunks."""
    all_chunks: List[DocumentChunk] = []
    for path in sorted(data_dir.glob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue
        stem = path.stem
        # Greeting.txt is handled dynamically with live time awareness
        if stem.lower() == "greeting":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        title = _pretty_title(stem)
        if stem.lower() == "collage team":
            chunks = _chunk_directory_file(stem, title, text)
        elif stem.lower() == "schedule":
            # Always keep daily schedules intact in a single chunk so times never get split
            chunks = [
                DocumentChunk(
                    chunk_id=f"{stem}#0",
                    source=stem,
                    title=title,
                    section="Full Daily Schedule",
                    text=f"[{title}]\n{text}",
                )
            ]
        else:
            chunks = _chunk_structured_text(stem, title, text, max_chars=chunk_size, overlap=overlap)
        all_chunks.extend(chunks)
    return all_chunks


def build_chunks_from_notices(
    notices: List[Notice],
    chunk_size: int = 580,
    overlap: int = 90,
) -> List[DocumentChunk]:
    """Chunk all temporary notices with date metadata for live Kathmandu time-aware filtering."""
    notice_chunks: List[DocumentChunk] = []
    for n in notices:
        base_chunks = _chunk_structured_text(
            stem=f"notice:{n.id}",
            title=f"Notice: {n.title}",
            text=n.text,
            max_chars=chunk_size,
            overlap=overlap,
        )
        for ch in base_chunks:
            notice_chunks.append(
                DocumentChunk(
                    chunk_id=ch.chunk_id,
                    source=f"notice:{n.id}",
                    title=n.title,
                    section="College Notice",
                    text=ch.text,
                    kind="notice",
                    notice_id=n.id,
                    active_from=n.active_from,
                    expires_at=n.expires_at,
                )
            )
    return notice_chunks


class HybridRAGService:
    """Single unified Hybrid RAG index (FAISS dense + BM25 phonetic/lexical + RRF + Notice expiry filter)."""

    def __init__(
        self,
        cfg: Settings = settings,
        lexicon: Optional[NepaliLexicon] = None,
        notice_store: Optional[NoticeStore] = None,
    ) -> None:
        self.cfg = cfg
        self.lexicon = lexicon or NepaliLexicon.from_data_dir(cfg.data_dir)
        self.notice_store = notice_store or NoticeStore(cfg=cfg)
        self._embedder = None
        self._faiss_index: Optional[faiss.Index] = None
        self._chunks: List[DocumentChunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._fingerprint: str = ""

    def _get_embedder(self):
        if self._embedder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self.cfg.embed_device
            if dev == "cuda" and not torch.cuda.is_available():
                dev = "cpu"
            logger.info("Loading embedding model from %s on %s", self.cfg.embed_model_dir, dev)
            self._embedder = SentenceTransformer(str(self.cfg.embed_model_dir), device=dev)
        return self._embedder

    def _encode(self, texts: List[str]) -> np.ndarray:
        vecs = self._get_embedder().encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype="float32")

    def ensure_ready(self, force_rebuild: bool = False) -> None:
        """Load cached unified index or rebuild automatically if data/ or notices.json changed."""
        current_fp = _data_fingerprint(self.cfg.data_dir, self.notice_store.path)
        meta_path = self.cfg.rag_index_dir / "meta.json"
        faiss_path = self.cfg.rag_index_dir / "faiss.index"
        chunks_path = self.cfg.rag_index_dir / "chunks.json"

        if (
            not force_rebuild
            and self._faiss_index is not None
            and self._bm25 is not None
            and self._fingerprint == current_fp
        ):
            return

        if not force_rebuild and meta_path.exists() and faiss_path.exists() and chunks_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == current_fp and meta.get("schema_version") == RAG_SCHEMA_VERSION:
                    self._faiss_index = faiss.read_index(str(faiss_path))
                    raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                    self._chunks = [DocumentChunk(**c) for c in raw_chunks]
                    self._build_bm25()
                    self._fingerprint = current_fp
                    logger.info("Loaded unified RAG index (%d chunks).", len(self._chunks))
                    return
            except Exception:
                logger.warning("Cached RAG index invalid; rebuilding.", exc_info=True)

        self.rebuild_index(current_fp)

    def rebuild_index(self, fingerprint: Optional[str] = None) -> int:
        fp = fingerprint or _data_fingerprint(self.cfg.data_dir, self.notice_store.path)
        chunks = build_chunks_from_data(
            self.cfg.data_dir,
            chunk_size=self.cfg.rag_chunk_size,
            overlap=self.cfg.rag_chunk_overlap,
        )
        notice_chunks = build_chunks_from_notices(
            self.notice_store.raw_notices(),
            chunk_size=self.cfg.rag_chunk_size,
            overlap=self.cfg.rag_chunk_overlap,
        )
        chunks.extend(notice_chunks)
        if not chunks:
            raise RuntimeError(f"No readable documents found in {self.cfg.data_dir}")

        texts = [c.text for c in chunks]
        embeddings = self._encode(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.cfg.rag_index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.cfg.rag_index_dir / "faiss.index"))
        (self.cfg.rag_index_dir / "chunks.json").write_text(
            json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (self.cfg.rag_index_dir / "meta.json").write_text(
            json.dumps(
                {
                    "fingerprint": fp,
                    "schema_version": RAG_SCHEMA_VERSION,
                    "chunk_count": len(chunks),
                    "notice_chunk_count": len(notice_chunks),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        self._faiss_index = index
        self._chunks = chunks
        self._build_bm25()
        self._fingerprint = fp
        logger.info("Built unified Hybrid RAG index: %d chunks (%d notice chunks).", len(chunks), len(notice_chunks))
        return len(chunks)

    def _build_bm25(self) -> None:
        corpus_tokens = [phonetic_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus_tokens)

    @staticmethod
    def _expand_query_synonyms(query: str) -> str:
        low = (query or "").lower()
        extras: List[str] = []
        synonym_rules = (
            (r"\b(teacher|teachers|sirs?|staff|instructors?)\b", "faculty professor lecturer leadership names"),
            (r"\b(boss|head|leader|chief)\b", "principal chairperson president director hod"),
            (r"\b(address|location|where is kcc|reach)\b", "contact putalisadak lalupate kathmandu phone"),
            (r"\b(job|jobs|placement|work after)\b", "career opportunities placement cell"),
            (r"\b(fee|fees|cost|tuition|scholarship)\b", "admission eligibility requirements"),
        )
        for pat, add in synonym_rules:
            if re.search(pat, low):
                extras.append(add)
        return f"{query} {' '.join(extras)}".strip() if extras else query

    @staticmethod
    def _notice_state(chunk: DocumentChunk, cur_day: date) -> str:
        if chunk.kind != "notice":
            return "permanent"
        try:
            start = date.fromisoformat(chunk.active_from or cur_day.isoformat())
            end = date.fromisoformat(chunk.expires_at or cur_day.isoformat())
        except Exception:
            return "active"
        if cur_day < start:
            return "upcoming"
        if cur_day > end:
            return "expired"
        return "active"

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_dense_sim: float = 0.35,
        include_expired_notices: bool = False,
        today: Optional[date] = None,
    ) -> List[RetrievedChunk]:
        """Hybrid dense + BM25 (with Nepali phonetic tokens) + RRF + live notice expiry gating."""
        self.ensure_ready()
        assert self._faiss_index is not None and self._bm25 is not None

        cur_day = today or get_kathmandu_now(self.cfg).date()
        k = top_k or self.cfg.rag_top_k
        pool = min(len(self._chunks), max(k * 6, 32))
        expanded_q = self._expand_query_synonyms(query)

        def _allowed(idx: int) -> bool:
            st = self._notice_state(self._chunks[idx], cur_day)
            if st == "permanent" or st == "active":
                return True
            if st == "expired":
                return include_expired_notices
            return False  # upcoming notice is not active yet

        # 1. Dense semantic search (filtered strictly by notice status BEFORE ranking/gating!)
        q_vec = self._encode([expanded_q])
        dense_scores, dense_ids = self._faiss_index.search(q_vec, pool)
        dense_ranks: Dict[int, int] = {}
        dense_sim: Dict[int, float] = {}
        d_rank_counter = 0
        for idx, sim in zip(dense_ids[0], dense_scores[0]):
            i_idx = int(idx)
            if 0 <= i_idx < len(self._chunks) and _allowed(i_idx):
                d_rank_counter += 1
                dense_ranks[i_idx] = d_rank_counter
                dense_sim[i_idx] = float(sim)

        # 2. BM25 lexical + Nepali phonetic search: strip stopwords BEFORE phonetic expansion
        content_words = [w for w in re.findall(r"[a-z0-9]+", expanded_q.lower()) if w not in BM25_STOPWORDS]
        q_tokens = phonetic_tokenize(" ".join(content_words)) if content_words else []
        bm25_scores = self._bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self._chunks))
        bm25_sorted = np.argsort(bm25_scores)[::-1]
        bm25_ranks: Dict[int, int] = {}
        top_bm25 = 0.0
        b_rank_counter = 0
        for idx in bm25_sorted:
            i_idx = int(idx)
            sc = float(bm25_scores[i_idx])
            if sc <= 0.0:
                break
            if not _allowed(i_idx):
                continue
            b_rank_counter += 1
            if b_rank_counter == 1:
                top_bm25 = sc
            bm25_ranks[i_idx] = b_rank_counter
            if b_rank_counter >= pool:
                break

        # Detect explicitly mentioned Nepali people before gating
        mentioned_people = [p.lower() for p in self.lexicon.find_mentioned_people(query)]

        # Strict relevance gate: real KCC queries score ~0.50-0.75 dense; off-topic chatter scores ~0.07-0.18
        top_dense = max(dense_sim.values()) if dense_sim else 0.0
        if top_dense < min_dense_sim and not mentioned_people and top_bm25 < 10.0:
            return []

        # Boost active notices slightly if the visitor specifically asks about notices/events/deadlines
        asks_notice_topic = bool(
            re.search(r"\b(notice|notices|announcement|announcements|circular|holiday|exam|deadline|event|latest|new|expired)\b", query, re.IGNORECASE)
        )

        # 3. Reciprocal Rank Fusion (weighted slightly toward BM25 for exact Nepali names/acronyms)
        rrf_k = 60.0
        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: List[RetrievedChunk] = []

        for idx in candidate_ids:
            d_rank = dense_ranks.get(idx)
            b_rank = bm25_ranks.get(idx)
            score = 0.0
            if d_rank is not None:
                score += 1.0 / (rrf_k + d_rank)
                if dense_sim.get(idx, 0.0) >= 0.45:
                    score += 0.004 * dense_sim[idx]
            if b_rank is not None:
                score += 1.25 / (rrf_k + b_rank)

            chunk = self._chunks[idx]
            st = self._notice_state(chunk, cur_day)
            if asks_notice_topic and st == "active":
                score += 0.008
            elif asks_notice_topic and include_expired_notices and st == "expired":
                score += 0.006

            if mentioned_people:
                chunk_low = chunk.text.lower()
                if any(p in chunk_low for p in mentioned_people):
                    score += 0.05

            # Tag notice chunks dynamically with live Kathmandu validity status
            out_chunk = chunk
            if chunk.kind == "notice":
                if st == "expired":
                    tag = f"[EXPIRED NOTICE — Expired on {chunk.expires_at} — NO LONGER ACTIVE]\n"
                else:
                    tag = f"[ACTIVE NOTICE — Valid from {chunk.active_from} until {chunk.expires_at}]\n"
                out_chunk = replace(chunk, text=tag + chunk.text)

            fused.append(
                RetrievedChunk(
                    chunk=out_chunk,
                    score=score,
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                )
            )

        fused.sort(key=lambda r: r.score, reverse=True)
        return fused[:k]

    def status(self) -> Dict[str, object]:
        notice_chunks = sum(1 for c in self._chunks if c.kind == "notice")
        return {
            "ready": self._faiss_index is not None and self._bm25 is not None,
            "chunks": len(self._chunks),
            "notice_chunks": notice_chunks,
            "embed_device": self.cfg.embed_device,
            "people_in_lexicon": len(self.lexicon.people),
        }
