"""Auto-built Nepali name & KCC domain lexicon with phonetic + fuzzy repair."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

# Common English words that must never be mistakenly rewritten into Nepali names.
COMMON_ENGLISH_GUARD = {
    "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as", "ask", "at",
    "available", "be", "been", "before", "best", "between", "bit", "both", "busy", "but", "by",
    "can", "career", "cell", "city", "class", "classes", "club", "clubs", "college", "committee",
    "compare", "computer", "contact", "coordinator", "could", "course", "courses", "criteria",
    "curricular", "curriculum", "date", "day", "department", "departments", "details", "difference",
    "director", "do", "does", "doing", "education", "eligibility", "eligible", "email", "engineering",
    "evening", "event", "events", "exam", "facilities", "facility", "faculty", "fair", "fee", "fees",
    "find", "for", "free", "from", "full", "general", "get", "give", "good", "greeting", "greetings",
    "have", "head", "hello", "help", "her", "here", "hey", "hi", "him", "his", "hod", "hours", "how",
    "i", "in", "info", "information", "infrastructure", "instructor", "international", "internship",
    "introduce", "introduction", "is", "it", "its", "job", "jobs", "know", "lab", "labs", "lead",
    "leader", "lecture", "lecturer", "library", "list", "location", "maam", "mam", "management",
    "many", "me", "member", "members", "morning", "more", "my", "name", "names", "need", "new",
    "next", "night", "no", "not", "now", "number", "of", "office", "okay", "on", "one", "open",
    "opportunities", "opportunity", "or", "other", "our", "overview", "phone", "placement", "please",
    "president", "principal", "professor", "program", "programs", "research", "requirement",
    "requirements", "right", "room", "routine", "schedule", "scholarship", "school", "science",
    "secretary", "semester", "semesters", "service", "services", "she", "should", "sir", "social",
    "some", "specialization", "sports", "staff", "structure", "student", "students", "studies",
    "study", "subject", "subjects", "support", "teach", "teacher", "teachers", "teaching", "team",
    "tech", "technical", "technology", "tell", "thank", "thanks", "that", "the", "their", "them",
    "there", "these", "they", "this", "those", "time", "timetable", "to", "today", "tomorrow",
    "treasurer", "undergraduate", "university", "us", "vice", "visit", "want", "was", "we", "website",
    "welcome", "what", "when", "where", "which", "who", "why", "will", "with", "work", "working",
    "would", "yes", "you", "your",
}

# Core KCC terms, places, and academic acronyms always in the lexicon.
CORE_DOMAIN_TERMS: Tuple[str, ...] = (
    "Kantipur City College",
    "KCC",
    "Putalisadak",
    "Lalupate Marga",
    "Kathmandu",
    "Purbanchal University",
    "BCA-IT",
    "BCA",
    "BIT",
    "BBA",
    "BBS",
    "BASW",
    "BE Computer",
    "MAMCJ",
    "IAESTE",
    "SDSN",
    "SQC",
    "RMC",
    "CSDR",
    "Namaste",
    "Ravi Sir",
)

# High-confidence ASR confusion rules observed in Nepali-accented speech.
DIRECT_ASR_FIXES: Tuple[Tuple[str, str], ...] = (
    (r"\bb\s*\.?\s*c\s*\.?\s*a\s*[- ]?\s*i\s*\.?\s*t\b", "BCA-IT"),
    (r"\b(?:bca\s*id|bcaid|bcait|pca\s*it|vca\s*it)\b", "BCA-IT"),
    (r"\bpca\s+(course|program|eligibility|semester|career|fee|fees)\b", r"BCA-IT \1"),
    (r"\bb\s*\.?\s*a\s*\.?\s*s\s*\.?\s*w\b", "BASW"),
    (r"\bb\s*\.?\s*b\s*\.?\s*s\b", "BBS"),
    (r"\bb\s*\.?\s*b\s*\.?\s*a\b", "BBA"),
    (r"\bb\s*\.?\s*i\s*\.?\s*t\b", "BIT"),
    (r"\bk\s*\.?\s*c\s*\.?\s*c\b", "KCC"),
    (r"\b(?:rubbish|ravish|rabish|robbie|ravi|rabi)\s*,?\s*(sir|sur|sar)\b", "Ravi Sir"),
    (r"\b(?:rabisar|ravisar|rabisir|ravisir|robisaur|robisaurus)\b", "Ravi Sir"),
    (r"\b(?:kantipoor|cantipur|cantapore|kantepur|kanti\s+pur)\b", "Kantipur"),
    (r"\b(?:putali\s*sadak|pudelisadak|put\s+a\s+lease\s+a\s+duck|putalisadok)\b", "Putalisadak"),
    (r"\b(?:purbanchal|purvanchal|purbanchol)\b", "Purbanchal"),
    (r"\b(?:namastey|namastay|namasthe)\b", "Namaste"),
    (r"\b(?:cirricular|curicular)\b", "curricular"),
    (r"\bplacement\s+sale\b", "Placement Cell"),
)

HONORIFIC_RE = re.compile(r"^(?:Er\.?|Dr\.?|Prof\.?|Mr\.?|Ms\.?|Mrs\.?)\s*", re.IGNORECASE)
ROLE_LINE_KEYWORDS = (
    "professor", "lecturer", "instructor", "assistant", "coordinator", "principal",
    "chairperson", "president", "director", "hod", "head", "advisor", "school of",
    "faculty", "department", "member", "university", "univeristy", "univerisity",
    "mca", "mba", "mbs", "msc", "phd", "ph.d", "be ", "bca", "bit", "ma ", "med",
    "mit", "mamcj", "m.tech", "m.phil", "master", "bachelor", "student affair",
    "rmc", "csdr", "subject committee", "teaching", "lab ", "officer", "coach",
    "mass communication", "it",
)


def nepali_phonetic_key(text: str) -> str:
    """Normalize Nepali-English spelling and pronunciation variations into a phonetic key.

    Examples:
        'Rabi Shrestha' and 'Ravi Sresta' -> 'rabi sresta'
        'Pralhad Karki' and 'Prahlad Karkee' -> 'pralad karki'
        'Niroula' and 'Niraula' -> 'nirola'
        'Chhetri' and 'Chettri' -> 'chetri'
    """
    s = (text or "").lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""

    out_tokens: List[str] = []
    for tok in s.split():
        # Collapse 2+ identical consecutive letters (karkee -> karke, kattel -> katel)
        t = re.sub(r"(.)\1+", r"\1", tok)
        # Nepali consonant & vowel equivalences
        t = t.replace("chh", "ch")
        t = t.replace("sh", "s")
        t = t.replace("ph", "f")
        t = t.replace("bh", "b")
        t = t.replace("dh", "d")
        t = t.replace("gh", "g")
        t = t.replace("jh", "j")
        t = t.replace("kh", "k")
        t = t.replace("th", "t")
        t = t.replace("lh", "l")
        t = t.replace("rh", "r")
        t = t.replace("nh", "n")
        t = t.replace("v", "b")
        t = t.replace("w", "b")
        t = t.replace("z", "j")
        t = re.sub(r"c(?=[aoukrtlnm]|$)", "k", t)
        t = t.replace("ee", "i").replace("oo", "u").replace("aa", "a")
        t = t.replace("ou", "o").replace("au", "o").replace("ai", "e").replace("ei", "e")
        if len(t) > 2:
            t = t[0] + t[1:].replace("y", "i")
        if len(t) > 3 and t.endswith("le"):
            t = t[:-2] + "el"
        if len(t) > 2 and t.endswith("h") and not t.endswith("ch"):
            t = t[:-1]
        t = re.sub(r"(.)\1+", r"\1", t)
        out_tokens.append(t)
    return " ".join(out_tokens)


def phonetic_tokenize(text: str) -> List[str]:
    """Return both raw lowercase tokens and Nepali phonetic tokens for BM25 indexing."""
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    tokens = list(raw)
    for tok in raw:
        if len(tok) >= 3 and not tok.isdigit():
            pk = nepali_phonetic_key(tok)
            if pk and pk != tok:
                tokens.append(pk)
    return tokens


@dataclass
class NepaliLexicon:
    people: List[str] = field(default_factory=list)
    surnames: List[str] = field(default_factory=list)
    first_names: List[str] = field(default_factory=list)
    domain_terms: List[str] = field(default_factory=list)
    _phrase_index: List[Tuple[str, str, str, int]] = field(default_factory=list, repr=False)
    _token_index: Dict[str, List[str]] = field(default_factory=dict, repr=False)
    _unique_tokens: List[Tuple[str, str]] = field(default_factory=list, repr=False)

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> "NepaliLexicon":
        people_set: Dict[str, str] = {}

        def _add_person(raw_name: str) -> None:
            cleaned = re.sub(r"\s+", " ", (raw_name or "").strip(" -–—:\t\r\n"))
            if not cleaned or len(cleaned) < 3:
                return
            # Remove parenthetical alternate surname into separate variant too
            alt = re.search(r"\(([^)]+)\)", cleaned)
            base = re.sub(r"\s*\([^)]*\)", "", cleaned).strip()
            bare = HONORIFIC_RE.sub("", base).strip()
            if not bare:
                return
            words = [w for w in re.findall(r"[A-Za-z\.]+", bare) if w]
            if len(words) < 2 or len(words) > 5:
                return
            # Reject role lines mistakenly caught as names
            low = bare.lower()
            if any(k in low for k in ROLE_LINE_KEYWORDS):
                return
            people_set.setdefault(bare.lower(), bare)
            if alt:
                alt_surname = alt.group(1).strip()
                if alt_surname and len(alt_surname.split()) == 1:
                    alt_full = f"{words[0]} {alt_surname}"
                    people_set.setdefault(alt_full.lower(), alt_full)

        # 1. Extract from collage team.txt (blocks separated by blank lines)
        team_file = data_dir / "collage team.txt"
        if team_file.exists():
            lines = team_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            prev_blank = True
            for line in lines:
                s = line.strip()
                if not s:
                    prev_blank = True
                    continue
                if prev_blank:
                    _add_person(s)
                    prev_blank = False
                elif re.match(r"^(?:Er\.?|Dr\.?)\s*[A-Z]", s):
                    _add_person(s)

        # 2. Extract from club rosters (Role: Name or Name - Role)
        for fname in ("IT club.txt", "sdsn club.txt", "sqc.txt"):
            fpath = data_dir / fname
            if not fpath.exists():
                continue
            for line in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    _, right = line.split(":", 1)
                    _add_person(right)

        creators_file = data_dir / "creators club.txt"
        if creators_file.exists():
            for line in creators_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = re.split(r"\s*[-–—]\s*", line.strip(), maxsplit=1)
                if len(parts) == 2:
                    left, right = parts
                    # Either "Name - Role" or "Role - Name"
                    if any(k in left.lower() for k in ("secretary", "treasurer", "lead", "president", "vp")):
                        _add_person(right)
                    else:
                        _add_person(left)

        # 3. Research committee
        rc_file = data_dir / "research Committee.txt"
        if rc_file.exists():
            for line in rc_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "–" in line or "-" in line:
                    left = re.split(r"\s*[–-]\s*", line.strip(), maxsplit=1)[0]
                    _add_person(left)

        # 4. Schedule file
        sched_file = data_dir / "schedule.txt"
        if sched_file.exists():
            for line in sched_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^Name:\s*(.+)$", line.strip(), re.IGNORECASE)
                if m:
                    name = m.group(1).strip()
                    people_set.setdefault(name.lower(), name)

        people = sorted(people_set.values())
        first_names_set: Dict[str, str] = {}
        surnames_set: Dict[str, str] = {}

        for full in people:
            parts = [p.strip(".") for p in full.split() if len(p.strip(".")) >= 3]
            if not parts:
                continue
            first = parts[0]
            last = parts[-1]
            if first.lower() not in COMMON_ENGLISH_GUARD:
                first_names_set.setdefault(first.lower(), first)
            if last.lower() not in COMMON_ENGLISH_GUARD and last.lower() != "sir":
                surnames_set.setdefault(last.lower(), last)

        lexicon = cls(
            people=people,
            first_names=sorted(first_names_set.values()),
            surnames=sorted(surnames_set.values()),
            domain_terms=list(CORE_DOMAIN_TERMS),
        )
        lexicon._build_indexes()
        logger.info(
            "Built Nepali lexicon: %d people, %d unique first names, %d surnames, %d domain terms.",
            len(lexicon.people),
            len(lexicon.first_names),
            len(lexicon.surnames),
            len(lexicon.domain_terms),
        )
        return lexicon

    def _build_indexes(self) -> None:
        phrases: List[Tuple[str, str, str, int]] = []
        seen = set()
        for entry in list(self.people) + list(self.domain_terms):
            norm = entry.lower().strip()
            if norm in seen:
                continue
            seen.add(norm)
            n_words = len(norm.split())
            if n_words >= 2:
                phrases.append((entry, norm, nepali_phonetic_key(norm), n_words))
        # Prefer longer matches first
        phrases.sort(key=lambda item: (-item[3], -len(item[0])))
        self._phrase_index = phrases

        # Build single-token Nepali name/surname index for rare proper nouns
        token_map: Dict[str, List[str]] = {}
        unique_tokens: Dict[str, str] = {}
        for name in list(self.surnames) + list(self.first_names) + ["Putalisadak", "Kantipur", "Purbanchal", "Namaste"]:
            low = name.lower()
            if len(low) < 4 or low in COMMON_ENGLISH_GUARD:
                continue
            pk = nepali_phonetic_key(low)
            token_map.setdefault(pk, []).append(name)
            unique_tokens.setdefault(low, name)
        self._token_index = token_map
        self._unique_tokens = [(canon, nepali_phonetic_key(canon)) for canon in unique_tokens.values()]

    def build_whisper_initial_prompt(self) -> str:
        """Rich KCC & Nepali faculty prompt for accurate name recognition (protected by anti-loop decoding)."""
        return (
            "Namaste. This is ANA, the receptionist at Kantipur City College (KCC) in Putalisadak, Kathmandu, "
            "affiliated with Purbanchal University. Programs include BCA-IT, BIT, BBA, BBS, BASW, BE Computer, and MAMCJ. "
            "Faculty and leaders include Ravi Sir, Raju Kattel, Suman Katwal, Dr. Pralhad Karki, Bhanu Bhakta Niroula, "
            "Rabi Shrestha, Ravi Khanal, Subash Rajkarnikar, Saroj Pandey, Deepak Bikram Thapa, Puja Pokharel, "
            "Ashim KC, Ranjan Dhungel, Gajendra Sharma, Rubim Shrestha, Rajiv Timalsina, and Bimochan Khadka."
        )

    def build_whisper_hotwords(self) -> str:
        """Concise hotwords list for faster-whisper decoder biasing."""
        terms = [
            "KCC", "Kantipur City College", "Putalisadak", "Purbanchal University",
            "BCA-IT", "BIT", "BBA", "BBS", "BASW", "MAMCJ", "IAESTE", "SDSN", "SQC", "Namaste",
            "Ravi Sir", "Raju Kattel", "Suman Katwal", "Pralhad Karki", "Bhanu Bhakta Niroula",
            "Rabi Shrestha", "Ravi Khanal", "Subash Rajkarnikar", "Saroj Pandey", "Puja Pokharel",
            "Ashim KC", "Ranjan Dhungel", "Gajendra Sharma", "Rubim Shrestha", "Rajiv Timalsina",
            "Bimochan Khadka", "Lamichhane", "Maharjan", "Humagain", "Poudel", "Silwal", "Shrestha",
            "Bhattarai", "Chaudhary", "Adhikari", "Thapa", "Chettri", "Khadka", "Basnet", "Gautam",
        ]
        return " ".join(terms)

    def repair_transcript(self, text: str) -> Tuple[str, List[str]]:
        """Apply direct ASR fixes + Nepali phonetic/fuzzy name repair safely."""
        original = re.sub(r"\s+", " ", (text or "").strip())
        if not original:
            return "", []

        repaired = original
        corrections: List[str] = []

        # Step 1: High-confidence acronym & ASR confusion fixes
        for pattern, replacement in DIRECT_ASR_FIXES:
            updated = re.sub(pattern, replacement, repaired, flags=re.IGNORECASE)
            if updated != repaired:
                corrections.append(f"regex->{replacement}")
                repaired = updated

        # Step 2: Multi-word Nepali person / institution phrase repair (sliding window)
        words = repaired.split()
        if len(words) >= 2:
            words, phrase_fixes = self._repair_phrases(words)
            corrections.extend(phrase_fixes)

        # Step 3: Single-word rare Nepali surname/location repair (conservative threshold)
        words, token_fixes = self._repair_single_tokens(words)
        corrections.extend(token_fixes)

        return " ".join(words).strip(), corrections

    def _repair_phrases(self, words: List[str]) -> Tuple[List[str], List[str]]:
        out = list(words)
        fixes: List[str] = []
        i = 0
        while i < len(out):
            matched = False
            for win in (3, 2):
                if i + win > len(out):
                    continue
                raw_span = out[i : i + win]
                clean_words = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w) for w in raw_span]
                if any(not w for w in clean_words):
                    continue
                # Skip if ALL words in the span are common English words
                if all(w.lower() in COMMON_ENGLISH_GUARD for w in clean_words):
                    continue
                # Don't let leading/trailing common English glue words get swallowed into a name
                if clean_words[0].lower() in COMMON_ENGLISH_GUARD or clean_words[-1].lower() in COMMON_ENGLISH_GUARD:
                    continue

                span_text = " ".join(clean_words)
                span_low = span_text.lower()
                span_pk = nepali_phonetic_key(span_low)

                best_entry = None
                best_score = 0.0
                for canonical, norm, pk, n_words in self._phrase_index:
                    if abs(n_words - win) > 1:
                        continue
                    if span_low == norm:
                        best_entry = canonical
                        best_score = 100.0
                        break
                    # Combined phonetic + surface score
                    p_score = fuzz.ratio(span_pk, pk)
                    s_score = fuzz.ratio(span_low, norm)
                    score = 0.65 * p_score + 0.35 * s_score
                    # Extra check: first letter of phonetic key should usually align
                    if span_pk and pk and span_pk[0] == pk[0]:
                        score += 2.0
                    # Boost when first name matches cleanly (e.g. "raju cuttle" -> "Raju Kattel")
                    span_parts = span_pk.split()
                    pk_parts = pk.split()
                    if len(span_parts) >= 2 and len(pk_parts) >= 2 and span_parts[0] == pk_parts[0]:
                        surname_sim = fuzz.ratio(span_parts[-1], pk_parts[-1])
                        if surname_sim >= 70.0:
                            score = max(score, 0.5 * 100.0 + 0.5 * surname_sim + 4.0)
                    if score > best_score:
                        best_score = score
                        best_entry = canonical

                if best_entry and best_score >= 83.0:
                    if best_entry.lower() == span_low:
                        # Exact multi-word match already correct; advance past full span so sub-slices aren't re-expanded
                        i += win
                        matched = True
                        break
                    # Preserve trailing punctuation on last token
                    trailing_punct = re.search(r"([?.!,;:]+)$", raw_span[-1])
                    suffix = trailing_punct.group(1) if trailing_punct else ""
                    replacement_words = best_entry.split()
                    replacement_words[-1] += suffix
                    out[i : i + win] = replacement_words
                    fixes.append(f"{span_text}->{best_entry} ({best_score:.0f})")
                    i += len(replacement_words)
                    matched = True
                    break
            if not matched:
                i += 1
        return out, fixes

    def _repair_single_tokens(self, words: List[str]) -> Tuple[List[str], List[str]]:
        out = list(words)
        fixes: List[str] = []
        for idx, raw_w in enumerate(out):
            m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9\-]+)([^A-Za-z0-9]*)$", raw_w)
            if not m:
                continue
            pre, core, post = m.groups()
            low = core.lower()
            if len(low) < 5 or low in COMMON_ENGLISH_GUARD:
                continue
            pk = nepali_phonetic_key(low)
            if not pk or len(pk) < 4:
                continue

            # Exact phonetic match against a single unambiguous Nepali name/place
            exact_hits = self._token_index.get(pk, [])
            if len(exact_hits) == 1 and exact_hits[0].lower() != low:
                # Guard against accidental short word rewrite by checking surface similarity
                if fuzz.ratio(low, exact_hits[0].lower()) >= 68.0:
                    out[idx] = f"{pre}{exact_hits[0]}{post}"
                    fixes.append(f"{core}->{exact_hits[0]} (phonetic)")
                    continue

            # High-confidence fuzzy phonetic match for longer distinct surnames (6+ chars)
            if len(low) >= 6:
                best_canon = None
                best_score = 0.0
                for canon, c_pk in self._unique_tokens:
                    if len(canon) < 6:
                        continue
                    if pk[0] != c_pk[0]:
                        continue
                    score = 0.65 * fuzz.ratio(pk, c_pk) + 0.35 * fuzz.ratio(low, canon.lower())
                    if score > best_score:
                        best_score = score
                        best_canon = canon
                if best_canon and best_score >= 87.0 and best_canon.lower() != low:
                    out[idx] = f"{pre}{best_canon}{post}"
                    fixes.append(f"{core}->{best_canon} ({best_score:.0f})")
        return out, fixes

    def find_mentioned_people(self, query: str) -> List[str]:
        """Return matching people from the lexicon (full names, phonetic matches, or '<FirstName> Sir/Ma'am')."""
        q_clean = re.sub(r"'s\b", "", query or "")
        q_low = q_clean.lower()
        q_pk = nepali_phonetic_key(q_low)
        q_tokens = set(q_pk.split())
        matches: List[str] = []

        # 1. Full-name & multi-token phonetic matches
        for person in self.people:
            p_low = person.lower()
            p_pk = nepali_phonetic_key(p_low)
            p_tokens = [t for t in p_pk.split() if len(t) >= 3]
            if p_low in q_low or (p_pk and p_pk in q_pk):
                matches.append(person)
            elif len(p_tokens) >= 2 and all(t in q_tokens for t in p_tokens[:2]):
                matches.append(person)

        if matches:
            return matches

        # 2. Honorific first-name match (e.g. "Raju Sir", "Puja Ma'am", "Ravi Sir")
        honorific_m = re.findall(
            r"\b([A-Za-z]{3,20})\s+(?:sir|maam|ma'am|mam|teacher|lecturer|professor)\b",
            q_clean,
            flags=re.IGNORECASE,
        )
        candidate_firsts = [nepali_phonetic_key(w) for w in honorific_m if w.lower() not in COMMON_ENGLISH_GUARD]

        # 3. Distinct standalone first name ONLY when accompanied by college/schedule/inquiry context
        # (prevents mishearings like "Bina Frank Sinatra" from falsely matching "Bina Ghale" in IT Club)
        person_context_re = re.compile(
            r"\b(?:kcc|kantipur|college|club|department|faculty|teacher|schedule|timetable|routine|"
            r"class|doing|right now|principal|president|vice|hod|coordinator|lead|committee|student|"
            r"who is|tell me about|about)\b",
            re.IGNORECASE,
        )
        if not candidate_firsts and person_context_re.search(q_low):
            for tok in re.findall(r"[A-Za-z]{4,20}", q_clean):
                if tok.lower() not in COMMON_ENGLISH_GUARD:
                    candidate_firsts.append(nepali_phonetic_key(tok))

        for cand_pk in candidate_firsts:
            if not cand_pk:
                continue
            for person in self.people:
                first_pk = nepali_phonetic_key(person.split()[0])
                if first_pk == cand_pk and person not in matches:
                    matches.append(person)

        return matches
