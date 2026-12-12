"""Dedicated Regex + Fuzzy normalization for POST /api/v1/ocr/field-extract.

Isolated from the main PDF extraction pipeline so interactive crop-to-OCR
can handle wide user selections (label prefixes, bilingual text) and aggressive
OCR/CTC error recovery across dates, closed catalogs, and identity fields.
"""

from __future__ import annotations

from datetime import date
from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any

from app.services.kie_output import (
    CODE_FIELDS,
    DATE_FIELDS,
    clean_field_value,
    date_candidates,
    format_dmy,
    normalize_full_name,
)

# Map FE/API field aliases to internal normalizer keys (caller's field name is preserved in response)
FIELD_EXTRACT_ALIASES: dict[str, str] = {
    "passport_no": "passport_number",
    "pp": "passport_number",
    "nm": "full_name",
    "sex": "gender",
    "nat": "nationality",
    "pt": "passport_type",
    "vt": "visa_type",
    "ne": "number_of_entries",
    "dob": "date_of_birth",
    "in": "entry_date",
    "out": "exit_date",
    "pid": "passport_issue_date",
    "pex": "passport_expiration",
}

_MONTH_ALIASES: dict[str, int] = {
    name: idx
    for idx, names in enumerate(
        [
            ["january", "janvier", "janv", "jan"],
            ["february", "fevrier", "fevr", "fev", "feb"],
            ["march", "mars", "mar"],
            ["april", "avril", "avr", "apr"],
            ["may", "mai"],
            ["june", "juin", "jun"],
            ["july", "juillet", "juil", "jul"],
            ["august", "aout", "aug"],
            ["september", "septembre", "sept", "sep"],
            ["october", "octobre", "oct"],
            ["november", "novembre", "nov"],
            ["december", "decembre", "dec"],
        ],
        start=1,
    )
    for name in names
}

_PASSPORT_LABEL_STOPWORDS = frozenset(
    {
        "PASSPORT",
        "PASSEPORT",
        "NO",
        "NUM",
        "NUMBER",
        "SO",
        "HO",
        "CHIEU",
        "HC",
        "DOC",
        "DOCUMENT",
        "ID",
    }
)


def _strip_accents_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _collapse_repeats(text: str) -> str:
    return re.sub(r"(.)\1+", r"\1", text)


def _collapse_vietnamese_diacritic_stutter(text: str) -> str:
    """Collapse CTC double-vowel stutters where base+diacritic appear adjacent (e.g. Nhâật -> Nhật, Viêệt -> Việt)."""
    chars = list(text)
    if len(chars) < 2:
        return text
    out: list[str] = [chars[0]]
    for ch in chars[1:]:
        prev = out[-1]
        if prev.isalpha() and ch.isalpha():
            b_prev = _strip_accents_lower(prev)
            b_curr = _strip_accents_lower(ch)
            # Same base vowel (e.g. â + ậ, a + ạ, ư + ự, ô + ộ, ê + ệ)
            if b_prev == b_curr and b_prev in "aeiouy":
                # Keep the more accented character (longer NFKD decomposition)
                if len(unicodedata.normalize("NFKD", ch)) > len(unicodedata.normalize("NFKD", prev)):
                    out[-1] = ch
                continue
        out.append(ch)
    return "".join(out)


def strip_label_prefix(raw_text: str) -> str:
    """If user cropped a field label like 'Từ ngày: 10/08/2026', return the value after ':'."""
    cleaned = " ".join((raw_text or "").split()).strip()
    if ":" in cleaned:
        left, right = cleaned.split(":", 1)
        right = right.strip()
        # Only strip if the right side has meaningful content and left side looks like a label
        if right and not re.search(r"^\d{1,2}$", left.strip()):
            return right
    return cleaned


def _fix_ocr_digits(token: str) -> str:
    """Fix common OCR letter-for-digit confusions inside numeric date segments."""
    trans = str.maketrans({"o": "0", "O": "0", "i": "1", "I": "1", "l": "1", "|": "1"})
    return token.translate(trans)


def _collapse_single_duplicate_in_range(digits: str, target_len: int, lo: int, hi: int) -> str | None:
    """If removing 1 adjacent repeated digit yields a UNIQUE integer in [lo, hi], return it."""
    if len(digits) == target_len:
        val = int(digits)
        return digits if lo <= val <= hi else None
    if len(digits) != target_len + 1:
        return None
    valid: set[str] = set()
    for i in range(len(digits) - 1):
        if digits[i] == digits[i + 1]:
            cand = digits[:i] + digits[i + 1 :]
            val = int(cand)
            if lo <= val <= hi:
                valid.add(cand)
    return next(iter(valid)) if len(valid) == 1 else None


def _resolve_two_digit_year(yy: int, *, field_name: str | None) -> int:
    current_year = date.today().year
    y20 = 2000 + yy
    if field_name == "date_of_birth":
        return y20 if y20 <= current_year else 1900 + yy
    if field_name in {"entry_date", "exit_date", "passport_expiration", "issue_date"}:
        return y20 if yy <= 79 else 1900 + yy
    return y20 if y20 <= current_year + 20 else 1900 + yy


def _resolve_month_token(token: str) -> int | None:
    norm = re.sub(r"[^a-z]", "", _strip_accents_lower(token))
    if not norm:
        return None
    if norm in _MONTH_ALIASES:
        return _MONTH_ALIASES[norm]
    collapsed = _collapse_repeats(norm)
    if collapsed in _MONTH_ALIASES:
        return _MONTH_ALIASES[collapsed]
    if len(norm) < 3:
        return None
    best_by_month: dict[int, float] = {}
    for alias, month_num in _MONTH_ALIASES.items():
        if len(alias) < 3:
            continue
        s1 = SequenceMatcher(None, norm, alias, autojunk=False).ratio()
        s2 = SequenceMatcher(None, collapsed, _collapse_repeats(alias), autojunk=False).ratio() * 0.96
        score = max(s1, s2)
        if score > best_by_month.get(month_num, 0.0):
            best_by_month[month_num] = score
    ranked = sorted(best_by_month.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked:
        return None
    best_month, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score >= 0.78 and (best_score - second_score) >= 0.08:
        return best_month
    return None


def _valid_dmy(y: int | str, m: int | str, d: int | str) -> str | None:
    try:
        yi, mi, di = int(y), int(m), int(d)
    except (TypeError, ValueError):
        return None
    if not (1900 <= yi <= 2099):
        return None
    return format_dmy(yi, mi, di)


def _try_numeric_triplet(
    p1_raw: str, p2_raw: str, y_raw: str, *, prefer_dmy: bool, field_name: str | None
) -> str | None:
    p1 = _fix_ocr_digits(p1_raw)
    p2 = _fix_ocr_digits(p2_raw)
    ys = _fix_ocr_digits(y_raw)
    if not (p1.isdigit() and p2.isdigit() and ys.isdigit()):
        return None

    # Resolve year (4-digit, 5-digit CTC stutter, or 2-digit)
    if len(ys) == 2:
        year_str = str(_resolve_two_digit_year(int(ys), field_name=field_name))
    else:
        year_str = _collapse_single_duplicate_in_range(ys, 4, 1900, 2099)
    if not year_str:
        return None

    # Resolve day/month (1-2 digits, or 3-digit CTC stutter like 100->10 or 008->08)
    d1 = _collapse_single_duplicate_in_range(p1, 2, 1, 31) if len(p1) == 3 else p1
    m2 = _collapse_single_duplicate_in_range(p2, 2, 1, 12) if len(p2) == 3 else p2
    if d1 and m2:
        dmy = _valid_dmy(year_str, m2, d1)
        if dmy and prefer_dmy:
            return dmy

    m1 = _collapse_single_duplicate_in_range(p1, 2, 1, 12) if len(p1) == 3 else p1
    d2 = _collapse_single_duplicate_in_range(p2, 2, 1, 31) if len(p2) == 3 else p2
    if m1 and d2:
        mdy = _valid_dmy(year_str, m1, d2)
        if mdy:
            return mdy

    if d1 and m2:
        return _valid_dmy(year_str, m2, d1)
    return None


def normalize_field_extract_date(
    raw_text: str,
    *,
    field_name: str | None = None,
    prefer_dmy: bool = True,
) -> list[str]:
    """Parse broad date formats & OCR stutters into canonical dd/MM/yyyy."""
    cleaned = " ".join((raw_text or "").split()).strip()
    if not cleaned:
        return []

    # 1. Fast path: existing strict parser on cleaned & stripped text
    stripped = strip_label_prefix(cleaned)
    for text in (stripped, cleaned):
        cands = date_candidates(text, prefer_dmy=prefer_dmy)
        valid = [c for c in cands if 1900 <= int(c[-4:]) <= 2099]
        if valid:
            return valid

    # 2. Numeric dates with separators (/, -, ., \, |, or spaces) + OCR digit/CTC repair
    norm = _strip_accents_lower(stripped)
    sep_pat = r"(?:\s*[/\-.\|\\]\s*|\s+)"
    tok_num = r"[0-9oOilI|]"

    # 2a. ISO yyyy-MM-dd (including 5-digit CTC year like 20026-08-10)
    for ym, mm, dm in re.findall(
        rf"(?<![a-z0-9])({tok_num}{{4,5}}){sep_pat}({tok_num}{{1,3}}){sep_pat}({tok_num}{{1,3}})(?![a-z0-9])",
        stripped,
    ):
        ys = _collapse_single_duplicate_in_range(_fix_ocr_digits(ym), 4, 1900, 2099)
        ms = _fix_ocr_digits(mm)
        ds = _fix_ocr_digits(dm)
        if ys and ms.isdigit() and ds.isdigit():
            m_ok = _collapse_single_duplicate_in_range(ms, 2, 1, 12) if len(ms) == 3 else ms
            d_ok = _collapse_single_duplicate_in_range(ds, 2, 1, 31) if len(ds) == 3 else ds
            if m_ok and d_ok:
                res = _valid_dmy(ys, m_ok, d_ok)
                if res:
                    return [res]

    # 2b. dd/MM/yyyy, dd-MM-yyyy, dd.MM.yyyy, dd MM yyyy, dd/MM/yy, 5-digit CTC year, 3-digit CTC day/month
    for p1, p2, y in re.findall(
        rf"(?<![a-z0-9])({tok_num}{{1,3}}){sep_pat}({tok_num}{{1,3}}){sep_pat}({tok_num}{{2,5}})(?![a-z0-9])",
        stripped,
    ):
        if len(y) == 3:
            continue
        res = _try_numeric_triplet(p1, p2, y, prefer_dmy=prefer_dmy, field_name=field_name)
        if res:
            return [res]

    # 3. Vietnamese textual dates tolerant to OCR stutters ('ngay 3 thaang 12 naam 20026')
    for d_raw, m_raw, y_raw in re.findall(
        rf"(?<!\d)({tok_num}{{1,3}})\s+th[a-z]{{2,6}}\s+({tok_num}{{1,3}})\s+n[a-z]{{1,5}}\s+({tok_num}{{2,5}})(?!\d)",
        norm,
    ):
        if len(y_raw) == 3:
            continue
        res = _try_numeric_triplet(d_raw, m_raw, y_raw, prefer_dmy=True, field_name=field_name)
        if res:
            return [res]

    # 4. Bilingual ICAO passport & English/French textual month dates:
    #    e.g. '11 MAR / MARS 2029', '21 AUG/AOÛT 1988', '10-AUG-2026', '1er mai 2026', 'Augusst 10, 20026'
    # 4a. Day + Month(/Month2) + Year
    for d_raw, m1_raw, m2_raw, y_raw in re.findall(
        rf"(?<![a-z0-9])({tok_num}{{1,3}})(?:st|nd|rd|th|er)?[\s\-./]+([a-z]{{3,12}})\.?(?:\s*/\s*([a-z]{{3,12}})\.?)?[\s,\-./]+({tok_num}{{2,5}})(?![a-z0-9])",
        norm,
    ):
        if len(y_raw) == 3:
            continue
        m_num = _resolve_month_token(m1_raw) or (_resolve_month_token(m2_raw) if m2_raw else None)
        if m_num is None:
            continue
        res = _try_numeric_triplet(d_raw, str(m_num), y_raw, prefer_dmy=True, field_name=field_name)
        if res:
            return [res]

    # 4b. Month + Day + Year (e.g. 'August 10, 2026', 'Augusst 10 20026')
    for m_raw, d_raw, y_raw in re.findall(
        rf"(?<![a-z])([a-z]{{3,12}})\.?[\s\-./]+({tok_num}{{1,3}})(?:st|nd|rd|th|er)?[\s,\-./]+({tok_num}{{2,5}})(?![a-z0-9])",
        norm,
    ):
        if len(y_raw) == 3:
            continue
        m_num = _resolve_month_token(m_raw)
        if m_num is None:
            continue
        res = _try_numeric_triplet(d_raw, str(m_num), y_raw, prefer_dmy=True, field_name=field_name)
        if res:
            return [res]

    # 5. Compact 8-digit dates: ddMMyyyy (10082026) or yyyyMMdd (20260810)
    for compact in re.findall(rf"(?<![a-z0-9])({tok_num}{{8}})(?![a-z0-9])", stripped):
        digits = _fix_ocr_digits(compact)
        if not digits.isdigit():
            continue
        if digits[:2] in ("19", "20"):
            res = _valid_dmy(digits[:4], digits[4:6], digits[6:8])
            if res:
                return [res]
        res = _valid_dmy(digits[4:8], digits[2:4], digits[:2])
        if res:
            return [res]

    return []


def _catalog_probes(raw_text: str, norm_field: str) -> list[str]:
    cleaned = " ".join((raw_text or "").split()).strip()
    if not cleaned:
        return []
    probes: list[str] = []

    def add(val: str) -> None:
        punctuation = " ,.;:-/|()[]" if norm_field == "passport_type" else " ,.;:-/|()[]<>"
        v = " ".join(val.split()).strip(punctuation)
        if v and v not in probes:
            probes.append(v)

    stripped = strip_label_prefix(cleaned)
    add(stripped)
    if stripped != cleaned:
        add(cleaned)

    # Collapse Vietnamese CTC vowel-diacritic stutters (Nhâật Bản -> Nhật Bản, Viêệt Nam -> Việt Nam)
    for base in list(probes):
        vn_fixed = _collapse_vietnamese_diacritic_stutter(base)
        if vn_fixed != base:
            add(vn_fixed)

    # Special handling per catalog field
    if norm_field == "visa_type":
        m = re.search(r"\bNG\s*[-./]?\s*([1-4])\b", cleaned, flags=re.IGNORECASE)
        if m:
            add(f"NG{m.group(1)}")
    elif norm_field == "passport_type":
        compact_pt = cleaned.strip()
        if compact_pt:
            add(compact_pt)
            if len(compact_pt) == 1:
                add(compact_pt.upper())
    elif norm_field in {"gender", "nationality", "number_of_entries"}:
        # Bilingual / multi-segment crops (e.g. 'F / NỮ', 'JAPAN / NHẬT BẢN', 'Số lần NC / Entries: Multiple')
        for part in re.split(r"[/|;,()]+", stripped):
            part = part.strip()
            if part:
                add(part)
                vn_part = _collapse_vietnamese_diacritic_stutter(part)
                if vn_part != part:
                    add(vn_part)

    return probes


def normalize_field_extract_passport_no(raw_text: str) -> str | None:
    stripped = strip_label_prefix(raw_text)
    tokens = re.findall(r"[A-Za-z0-9]+", stripped.upper())
    if not tokens:
        return None
    filtered = [t for t in tokens if t not in _PASSPORT_LABEL_STOPWORDS]
    if not filtered:
        filtered = tokens
    # Prefer joining remaining tokens (handles 'HA 0000063' -> 'HA0000063')
    joined = "".join(filtered)
    if len(joined) >= 5 and any(ch.isdigit() for ch in joined):
        return joined
    # Fallback: pick longest alphanumeric token containing a digit
    digit_tokens = [t for t in filtered if any(ch.isdigit() for ch in t)]
    if digit_tokens:
        return max(digit_tokens, key=len)
    return joined or None


def normalize_field_extract_full_name(raw_text: str) -> str | None:
    stripped = strip_label_prefix(raw_text)
    # Remove leading form numbering (e.g. '1. ' or '1) ')
    stripped = re.sub(r"^\d+\s*[.)]\s*", "", stripped).strip()
    norm = normalize_full_name(stripped)
    if norm:
        # Remove trailing footnote digits (e.g. 'CIARA SARAH RICHARDS 3')
        norm = re.sub(r"(?:\s+\d+)+$", "", norm).strip()
    return norm or None


def normalize_field_extract_value(
    *,
    raw_text: str,
    field: str | None,
    catalog_mapper: Any,
    prefer_dmy: bool = True,
    issuing_country: str | None = None,
    issue_date: str | None = None,
) -> tuple[str | None, str | None, str, list[str]]:
    """Return (preserved_field_key, normalized_value, mapping_status, candidates)."""
    cleaned_raw = " ".join((raw_text or "").split()).strip()
    field_key = (field or "").strip().lower() or None
    if field_key and "." in field_key:
        field_key = field_key.split(".", 1)[1].strip() or None

    norm_field = FIELD_EXTRACT_ALIASES.get(field_key, field_key) if field_key else None

    if not cleaned_raw:
        return field_key, None, "NOT_APPLICABLE", []
    if not norm_field:
        return field_key, (clean_field_value("", cleaned_raw) or cleaned_raw), "NOT_APPLICABLE", []

    if norm_field in CODE_FIELDS and catalog_mapper is not None:
        ambiguous_candidates: list[str] = []
        for probe in _catalog_probes(cleaned_raw, norm_field):
            decision = catalog_mapper.map_decision(norm_field, probe, 1,
                issuing_country=issuing_country, issue_date=issue_date)
            if decision.status in {"EXACT", "ALIAS", "PATTERN", "FUZZY", "RULE"} and decision.canonical_value:
                return field_key, decision.canonical_value, "MAPPED", []
            if decision.status == "AMBIGUOUS" and not ambiguous_candidates:
                ambiguous_candidates = [
                    item["code"] for item in decision.candidates if item.get("code")
                ]
        if ambiguous_candidates:
            return field_key, (None if norm_field in {'passport_type', 'sender_organization'} else ambiguous_candidates[0]), "AMBIGUOUS", ambiguous_candidates
        if norm_field in {'passport_type', 'sender_organization'}:
            return field_key, None, 'UNMAPPED', []
        return field_key, cleaned_raw, "UNMAPPED", []

    if norm_field in DATE_FIELDS:
        cands = normalize_field_extract_date(
            cleaned_raw, field_name=norm_field, prefer_dmy=prefer_dmy
        )
        if cands:
            return field_key, cands[0], "NORMALIZED", cands[1:]
        return field_key, cleaned_raw, "UNMAPPED", []

    if norm_field == "full_name":
        norm_name = normalize_field_extract_full_name(cleaned_raw)
        return field_key, (norm_name or cleaned_raw), "NORMALIZED", []

    if norm_field == "passport_number":
        pp = normalize_field_extract_passport_no(cleaned_raw)
        return field_key, (pp or cleaned_raw), "NORMALIZED", []

    cleaned_free = clean_field_value(norm_field, cleaned_raw)
    return field_key, (cleaned_free or cleaned_raw), "NOT_APPLICABLE", []
