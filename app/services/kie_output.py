"""Provisional identities and multi-value output. No confidence winner selection."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from app.services.field_confidence import declared_score, entity_confidence, minimum_score
from app.services.business_catalog import decision_values

from app.schemas.production_extraction import (
    GroundedBusinessApplicant,
    GroundedBusinessNote,
    GroundedBusinessOutput,
    GroundedFieldValue,
    MultiValueBusinessApplicant,
    MultiValueBusinessNote,
    MultiValueBusinessOutput,
    ProductionCatalogMappingReport,
)

FIELD_LABELS = {
    "note.note_number": "NOTE_NUMBER",
    "note.reference_number": "REFERENCE_NUMBER",
    "note.issue_date": "NOTE_ISSUE_DATE",
    "note.issue_place": "NOTE_ISSUE_PLACE",
    "note.sender_organization": "SENDER_ORGANIZATION",
    "note.recipient_organization": "RECIPIENT_ORGANIZATION",
    **{
        "applicant." + f: f.upper()
        for f in (
            "full_name",
            "date_of_birth",
            "gender",
            "nationality",
            "passport_number",
            "passport_type",
            "passport_issue_date",
            "passport_expiration",
            "passport_issuing_authority",
            "visa_type",
            "number_of_entries",
            "entry_date",
            "exit_date",
            "proposed_place_of_visa_collection",
            "port_of_entry",
            "occupation",
            "job_title",
            "organization",
        )
    },
}
CODE_FIELDS = {
    "sender_organization",
    "gender",
    "nationality",
    "passport_type",
    "visa_type",
    "number_of_entries",
    "request_type_code",
}
DATE_FIELDS = {
    "issue_date",
    "date_of_birth",
    "passport_issue_date",
    "passport_expiration",
    "entry_date",
    "exit_date",
}


def literal(entity):
    return " ".join(" ".join(s["text"] for s in entity["text_spans"]).split())


def person_candidates(record):
    # Compatibility entry point; production also consumes owners/unresolved evidence.
    from app.services.kie_identity import resolve_identities

    return resolve_identities(record).people


def format_dmy(y: int | str, m: int | str, d: int | str) -> str | None:
    try:
        return date(int(y), int(m), int(d)).strftime("%d/%m/%Y")
    except ValueError:
        return None


def date_candidates(value, *, prefer_dmy: bool = True):
    """Parse explicit complete dates. Prioritizes dd/MM/yyyy and outputs dd/MM/yyyy."""
    if not value:
        return []
    normalized = "".join(
        c for c in unicodedata.normalize("NFKD", str(value).casefold()) if not unicodedata.combining(c)
    )
    out = []

    def add(y, m, d):
        formatted = format_dmy(y, m, d)
        if formatted and formatted not in out:
            out.append(formatted)

    # 1. Numeric dd/MM/yyyy (or dd-MM-yyyy / dd.MM.yyyy, or stitched 'dd/MM yyyy') prioritized first
    for p1, p2, y in re.findall(
        r"(?<!\d)(\d{1,2})\s*[/.-]\s*(\d{1,2})(?:\s*[/.-]\s*|\s+)((?:19|20)\d{2}|\d{4})(?!\d)",
        normalized,
    ):
        dmy_ok = format_dmy(y, p2, p1)
        if prefer_dmy:
            if dmy_ok:
                if dmy_ok not in out:
                    out.append(dmy_ok)
            else:
                # Fallback to MM/dd/yyyy only when dd/MM/yyyy is invalid (e.g. 08/25/2027)
                add(y, p1, p2)
        else:
            if dmy_ok and dmy_ok not in out:
                out.append(dmy_ok)
            if int(p1) <= 12 and int(p2) <= 12 and p1 != p2:
                add(y, p1, p2)

    # 2. ISO yyyy-MM-dd (only if not already parsed)
    if not out:
        for y, m, d in re.findall(r"(?<!\d)(\d{4})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{1,2})(?!\d)", normalized):
            add(y, m, d)

    # 3. Textual months (English / French / Vietnamese)
    if not out:
        months = {
            name: i
            for i, names in enumerate(
                [
                    ["january", "janvier", "jan"],
                    ["february", "fevrier", "feb"],
                    ["march", "mars", "mar"],
                    ["april", "avril", "apr"],
                    ["may", "mai"],
                    ["june", "juin", "jun"],
                    ["july", "juillet", "jul"],
                    ["august", "aout", "aug"],
                    ["september", "septembre", "sep", "sept"],
                    ["october", "octobre", "oct"],
                    ["november", "novembre", "nov"],
                    ["december", "decembre", "dec"],
                ],
                1,
            )
            for name in names
        }
        for d, m, y in re.findall(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)[,\s]+(\d{4})(?!\d)", normalized):
            if m in months:
                add(y, months[m], d)
        for m, d, y in re.findall(r"([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?[,\s]+(\d{4})(?!\d)", normalized):
            if m in months:
                add(y, months[m], d)
        for d, m, y in re.findall(r"(?<!\d)(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(\d{4})(?!\d)", normalized):
            add(y, m, d)
    return out


def unproject_bbox_to_original(
    bbox: list[int] | tuple[int, int, int, int],
    *,
    original_width: int,
    original_height: int,
    rotation_angle: int = 0,
    crop_box: list[int] | tuple[int, int, int, int] | None = None,
    scale: float = 1.0,
) -> list[int]:
    """Map a bbox from processed OCR space (scaled -> cropped -> rotated) back to original PDF page pixels."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    eff_scale = float(scale) if scale and scale > 0 else 1.0
    x1 /= eff_scale
    y1 /= eff_scale
    x2 /= eff_scale
    y2 /= eff_scale

    if crop_box is not None and len(crop_box) == 4:
        cx1, cy1 = float(crop_box[0]), float(crop_box[1])
        x1 += cx1
        y1 += cy1
        x2 += cx1
        y2 += cy1

    w = int(original_width)
    h = int(original_height)
    angle = int(rotation_angle) % 360
    # Inverse of PIL.Image.rotate(angle, expand=True) (counter-clockwise).
    if angle == 90:
        ox1, oy1, ox2, oy2 = w - y2, x1, w - y1, x2
    elif angle == 180:
        ox1, oy1, ox2, oy2 = w - x2, h - y2, w - x1, h - y1
    elif angle == 270:
        ox1, oy1, ox2, oy2 = y1, h - x2, y2, h - x1
    else:
        ox1, oy1, ox2, oy2 = x1, y1, x2, y2

    ix1 = max(0, min(w - 1, int(round(min(ox1, ox2)))))
    iy1 = max(0, min(h - 1, int(round(min(oy1, oy2)))))
    ix2 = max(ix1 + 1, min(w, int(round(max(ox1, ox2)))))
    iy2 = max(iy1 + 1, min(h, int(round(max(oy1, oy2)))))
    return [ix1, iy1, ix2, iy2]


def _apply_bbox_padding(
    bbox: list[int] | None,
    page_w: int | None,
    page_h: int | None,
    pad_x: int,
    pad_y: int,
) -> list[int] | None:
    if bbox is None or (pad_x <= 0 and pad_y <= 0):
        return bbox
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = x2 + pad_x
    y2 = y2 + pad_y
    if page_w:
        x2 = min(int(page_w), x2)
    if page_h:
        y2 = min(int(page_h), y2)
    return [x1, y1, x2, y2]


def _entity_location(
    record: dict, entity: dict, *, pad_x: int = 0, pad_y: int = 0
) -> tuple[int | None, list[int] | None, int | None, int | None]:
    pages = {p["page_id"]: p for p in record.get("input", {}).get("pages", [])}
    spans = entity.get("ocr_spans") or []
    if not spans:
        return None, None, None, None
    page_id = spans[0].get("page_id")
    page = pages.get(page_id)
    if page is None:
        return None, None, None, None
    # Extract integer page_number from page_id ("page_2") or case_page_order
    page_num = None
    if isinstance(page_id, str) and page_id.startswith("page_"):
        try:
            page_num = int(page_id.split("_", 1)[1])
        except ValueError:
            page_num = None
    if page_num is None:
        page_num = int(page.get("case_page_order", 1))
    tok_map = {t["ocr_review_token_id"]: t for t in page.get("tokens", [])}
    boxes = []
    for sp in spans:
        if sp.get("page_id") != page_id:
            continue
        tok = tok_map.get(sp.get("ocr_review_token_id"))
        if not tok:
            continue
        x1, y1, x2, y2 = tok["bbox"]
        length = max(1, len(tok.get("text", "")))
        s0 = max(0, min(length, int(sp.get("start", 0))))
        s1 = max(s0 + 1, min(length, int(sp.get("end", length))))
        bx1 = round(x1 + (x2 - x1) * s0 / length)
        bx2 = round(x1 + (x2 - x1) * s1 / length)
        boxes.append((min(bx1, bx2), int(y1), max(bx1, bx2), int(y2)))
    if not boxes:
        return page_num, None, None, None
    bbox = [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]
    img = page.get("ocr_image") or {}
    transform = page.get("page_transform")
    if isinstance(transform, dict):
        orig_w = transform.get("original_width") or img.get("width")
        orig_h = transform.get("original_height") or img.get("height")
        if orig_w and orig_h:
            orig_bbox = unproject_bbox_to_original(
                bbox,
                original_width=int(orig_w),
                original_height=int(orig_h),
                rotation_angle=int(transform.get("rotation_angle", 0) or 0),
                crop_box=transform.get("crop_box"),
                scale=float(transform.get("scale", 1.0) or 1.0),
            )
            orig_bbox = _apply_bbox_padding(orig_bbox, int(orig_w), int(orig_h), pad_x, pad_y)
            return page_num, orig_bbox, int(orig_w), int(orig_h)
    pw, ph = img.get("width"), img.get("height")
    bbox = _apply_bbox_padding(bbox, pw, ph, pad_x, pad_y)
    return page_num, bbox, pw, ph


_NAME_HONORIFICS = frozenset({"MR", "MRS", "MS", "MISS", "DR", "PROF", "HE", "HON", "ONG", "BA", "CO"})


def name_token_set(value: str | None) -> frozenset[str]:
    norm = normalize_full_name(value)
    if not norm:
        return frozenset()
    ascii_norm = "".join(
        c for c in unicodedata.normalize("NFKD", norm) if not unicodedata.combining(c)
    )
    tokens = [
        t for t in re.findall(r"[A-Z]+", ascii_norm)
        if len(t) >= 2 and t not in _NAME_HONORIFICS
    ]
    return frozenset(tokens)


def fuzzy_name_tokens_match(
    name_a: str | None,
    name_b: str | None,
    *,
    min_token_ratio: float = 0.85,
) -> bool:
    """Order-independent 1-to-1 fuzzy token match tolerating 1-char OCR typos (e.g. ARTUROS vs ARTURO)."""
    from difflib import SequenceMatcher

    sa = name_token_set(name_a)
    sb = name_token_set(name_b)
    if len(sa) < 2 or len(sa) != len(sb):
        return False
    if sa == sb:
        return True
    remaining = list(sb - sa)
    unmatched = list(sa - sb)
    if len(unmatched) != len(remaining):
        return False
    for tok_a in unmatched:
        best_idx = -1
        best_ratio = 0.0
        for idx, tok_b in enumerate(remaining):
            ratio = SequenceMatcher(None, tok_a, tok_b).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx
        if best_idx < 0 or best_ratio < min_token_ratio:
            return False
        remaining.pop(best_idx)
    return True


def is_usable_passport_mrz(result: Any) -> bool:
    """Reject MRZ garbage that fails ICAO checksums or contains digits in MRZ names."""
    if not getattr(result, "found", False):
        return False
    if getattr(result, "checksum_pass", False):
        return True
    fields = getattr(result, "fields", None) or {}
    surname = str(fields.get("surname") or "").strip()
    given = str(fields.get("given_names") or "").strip()
    # ICAO 9303 MRZ names contain only A-Z and separators, never digits
    if any(ch.isdigit() for ch in surname) or any(ch.isdigit() for ch in given):
        return False
    checks = getattr(result, "checks", None) or []
    if checks:
        def _chk_name(c: Any) -> str:
            return str(c.get("name") if isinstance(c, dict) else getattr(c, "name", "") or "")
        def _chk_pass(c: Any) -> bool:
            return bool(c.get("passed") if isinstance(c, dict) else getattr(c, "passed", False))

        passed_count = sum(1 for c in checks if _chk_pass(c))
        doc_checks = [c for c in checks if _chk_name(c) == "document_number"]
        doc_passed = any(_chk_pass(c) for c in doc_checks) if doc_checks else False
        if not doc_passed or passed_count < 2:
            return False
    doc_num = re.sub(r"[^A-Z0-9]", "", str(fields.get("document_number") or "").upper())
    return bool(doc_num)


_LEADING_JUNK_CHARS = " \t\r\n,.;:–—-_/\\|•*'\"“”‘’"
_TRAILING_JUNK_CHARS = " \t\r\n,;:–—-_/\\|•*'\"“”‘’"
_VALID_TRAILING_DOT_RE = re.compile(
    r"(?:(?:^|[\s(/])(?:[A-Za-z]\.){2,}|(?:^|\s)(?:Inc|Ltd|Co|Corp|Jr|Sr|Dr|Mr|Mrs|Ms|Prof|St)\.$)",
    re.IGNORECASE,
)


def _strip_unmatched_brackets(text: str) -> str:
    pairs = (("(", ")"), ("[", "]"), ("{", "}"))
    changed = True
    while changed and text:
        changed = False
        for op, cl in pairs:
            while text.startswith(cl):
                text = text[1:].lstrip(_LEADING_JUNK_CHARS)
                changed = True
            while text.endswith(op):
                text = text[:-1].rstrip(_TRAILING_JUNK_CHARS)
                changed = True
            if text.startswith(op) and text.count(op) > text.count(cl):
                text = text[1:].lstrip(_LEADING_JUNK_CHARS)
                changed = True
            if text.endswith(cl) and text.count(cl) > text.count(op):
                text = text[:-1].rstrip(_TRAILING_JUNK_CHARS)
                changed = True
    return text


def clean_field_value(field_name: str, value: str | None) -> str | None:
    """Shared cleaner for all final business field values (trim + strip leading/trailing junk punctuation)."""
    if value is None:
        return None
    if field_name == "full_name":
        return normalize_full_name(value)
    text = " ".join(str(value).split())
    if not text:
        return None
    if field_name in CODE_FIELDS or field_name in DATE_FIELDS:
        return text
    if field_name == "passport_number":
        cleaned_pp = text.strip(_LEADING_JUNK_CHARS + "()[]{}").upper()
        cleaned_pp = " ".join(cleaned_pp.split())
        return cleaned_pp or None

    # Normalize stray spaces before mid-sentence punctuation (e.g. "Hanoi , Vietnam" -> "Hanoi, Vietnam")
    text = re.sub(r"\s+([,;:])", r"\1", text)
    # Strip leading & trailing junk punctuation while preserving valid abbreviations (e.g. U.S., Ltd.)
    while text:
        prev = text
        text = text.lstrip(_LEADING_JUNK_CHARS)
        text = text.rstrip(_TRAILING_JUNK_CHARS)
        while text.endswith(".") and not _VALID_TRAILING_DOT_RE.search(text):
            text = text[:-1].rstrip(_TRAILING_JUNK_CHARS)
        text = _strip_unmatched_brackets(text)
        if text == prev:
            break
    text = " ".join(text.split())
    return text or None


def normalize_full_name(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split()).strip(" ,.;:-/\\|()[]{}")
    cleaned = " ".join(cleaned.split())
    return cleaned.upper() if cleaned else None


def distinct_value_key(field_name: str, value: str | None) -> str:
    """Canonical deduplication key for SELECT DISTINCT on field arrays."""
    if value is None:
        return ""
    if field_name == "full_name":
        return normalize_full_name(value) or ""
    if field_name == "passport_number":
        return re.sub(r"[^A-Z0-9]", "", str(value).upper())
    cleaned = " ".join(str(value).split()).strip(" ,.;:-/\\|")
    return " ".join(cleaned.split()).upper()


def build_output(record, relations, mapper, *, prefer_dmy: bool = True):
    entities = {e["entity_id"]: e for e in record["annotation"]["entities"]}
    people = [s for s in record["annotation"]["subjects"] if s["kind"] == "APPLICANT"]
    output = MultiValueBusinessOutput(
        note=MultiValueBusinessNote(), applicants=[MultiValueBusinessApplicant() for _ in people]
    )
    destinations = {
        s["subject_id"]: (i, a)
        for i, (s, a) in enumerate(zip(people, output.applicants, strict=True), 1)
    }
    warnings = [
        "SER_RE_EXPERIMENTAL: entity boundaries and cross-page associations require checking.",
        "PERSON_ROLE_UNVERIFIED: source records still require applicant-role review.",
        "REQUEST_TYPE_UNSUPPORTED: checkpoint has no request-type classifier; no code invented.",
    ]
    entries = []
    for relation in relations:
        if relation["decision"] != "LINK":
            continue
        scope, field = relation["field_key"].split(".", 1)
        if scope == "note":
            index, destination = None, output.note
        else:
            index, destination = destinations[relation["subject_id"]]
        if field not in type(destination).model_fields:
            continue
        raw = literal(entities[relation["entity_id"]])
        if field in CODE_FIELDS:
            decision = mapper.map_decision(field, raw, index)
            entries.append(decision.as_dict())
            if decision.status == "UNMAPPED":
                warnings.append(f"CATALOG_UNMAPPED: {field}={raw!r} for candidate {index}.")
                values = []
            elif decision.status == "AMBIGUOUS":
                warnings.append(
                    f"CATALOG_AMBIGUOUS: {field}={raw!r} for candidate {index}; "
                    "all plausible codes retained."
                )
                values = [item["code"] for item in decision.candidates]
            else:
                values = [decision.canonical_value] if decision.canonical_value else []
        elif field in DATE_FIELDS:
            values = date_candidates(raw, prefer_dmy=prefer_dmy)
            if not values:
                warnings.append(f"DATE_UNRESOLVED: {field}={raw!r} for candidate {index}.")
            if len(values) > 1:
                warnings.append(
                    f"DATE_AMBIGUOUS: {field}={raw!r}; all explicit interpretations retained."
                )
        elif field == "full_name":
            norm = normalize_full_name(raw)
            values = [norm] if norm else []
        else:
            cleaned_val = clean_field_value(field, raw)
            values = [cleaned_val] if cleaned_val else []
        target = getattr(destination, field)
        for value in values:
            val_key = distinct_value_key(field, value)
            if not any(
                v is not None and distinct_value_key(field, v) == val_key
                for v in target
            ):
                target[:] = [v for v in target if v is not None]
                target.append(value)
    for i, applicant in enumerate(output.applicants, 1):
        for field in type(applicant).model_fields:
            if len(getattr(applicant, field)) > 1:
                warnings.append(
                    f"MULTIPLE_VALUES: candidate {i} field {field}; no confidence winner chosen."
                )
    report = ProductionCatalogMappingReport(
        catalog_version=mapper.version,
        entries=entries,
        unmapped_count=sum(e["status"] == "UNMAPPED" for e in entries),
    )
    return output, report, list(dict.fromkeys(warnings))


def build_grounded_output(
    record,
    relations,
    mapper,
    *,
    prefer_dmy: bool = True,
    engine: str = "ser_re",
    warnings: list[str] | None = None,
    pad_x: int = 0,
    pad_y: int = 0,
) -> GroundedBusinessOutput:
    """Build grounded output where every extracted value carries its page number & pixel bbox."""
    entities = {e["entity_id"]: e for e in record["annotation"]["entities"]}
    people = [s for s in record["annotation"]["subjects"] if s["kind"] == "APPLICANT"]
    grounded = GroundedBusinessOutput(
        note=GroundedBusinessNote(),
        applicants=[GroundedBusinessApplicant() for _ in people],
        engine=engine,
        fallback_used=False,
        warnings=list(warnings or []),
    )
    destinations = {
        s["subject_id"]: (i, a)
        for i, (s, a) in enumerate(zip(people, grounded.applicants, strict=True), 1)
    }
    token_scores = {(page['page_id'], token['ocr_review_token_id']): token.get('confidence')
                    for page in record['input'].get('pages', []) for token in page.get('tokens', [])}
    for relation in relations:
        if relation["decision"] != "LINK":
            continue
        scope, field = relation["field_key"].split(".", 1)
        if scope == "note":
            index, destination = None, grounded.note
        else:
            index, destination = destinations[relation["subject_id"]]
        if field not in type(destination).model_fields:
            continue
        ent = entities[relation["entity_id"]]
        raw = literal(ent)
        if field in CODE_FIELDS:
            decision = mapper.map_decision(field, raw, index)
            if decision.status == "AMBIGUOUS":
                values = [item["code"] for item in decision.candidates]
            else:
                values = [decision.canonical_value] if decision.canonical_value else []
        elif field in DATE_FIELDS:
            values = date_candidates(raw, prefer_dmy=prefer_dmy)
        elif field == "full_name":
            norm = normalize_full_name(raw)
            values = [norm] if norm else []
        else:
            cleaned_val = clean_field_value(field, raw)
            values = [cleaned_val] if cleaned_val else []
        if not values:
            continue
        page_num, bbox, pw, ph = _entity_location(record, ent, pad_x=pad_x, pad_y=pad_y)
        target = getattr(destination, field)
        for val in values:
            item = GroundedFieldValue(
                value=val,
                confidence_score=entity_confidence(ent, relation, token_scores),
                raw_text=raw,
                page=page_num,
                bbox=bbox,
                page_width=pw,
                page_height=ph,
            )
            val_key = distinct_value_key(field, item.value)
            if not any(
                distinct_value_key(field, existing.value) == val_key
                for existing in target
            ):
                target.append(item)
    return grounded


def merge_passport_into_grounded(
    grounded: GroundedBusinessOutput,
    passport_results,
    catalog_mapper,
    *,
    visa_form_results=None,
    format_dates_dmy: bool = True,
    pad_x: int = 0,
    pad_y: int = 0,
) -> GroundedBusinessOutput:
    """Merge MRZ passport & VISA_APPLICATION_FORM fields into GroundedBusinessOutput.

    Priority order (with SELECT DISTINCT keeping highest-priority source):
    - Identity & passport fields: 1. Passport (MRZ) -> 2. Note -> 3. Visa Application Form
    - Visa request fields:        1. Visa Application Form -> 2. Note
    """
    from app.services.multi_source_aggregation import (
        VISA_FORM_TO_APPLICANT_FIELD,
        VISA_REQUEST_FIELDS,
        normalize_visa_form_field,
    )

    merged = grounded.model_copy(deep=True)
    if not passport_results and not visa_form_results:
        return merged

    def _pp_key(val: str | None) -> str:
        return re.sub(r"[^A-Z0-9]", "", (val or "").upper())

    def _fmt_date(val: str | None) -> str | None:
        if not val or not format_dates_dmy:
            return val
        cands = date_candidates(val, prefer_dmy=True)
        return cands[0] if cands else val

    def _matches_existing(field_name: str, existing_val: str, new_val: str) -> bool:
        return distinct_value_key(field_name, existing_val) == distinct_value_key(field_name, new_val)

    def _upsert_grounded(target: list[GroundedFieldValue], field_name: str, item: GroundedFieldValue, *, prepend: bool) -> None:
        if prepend:
            target[:] = [
                existing for existing in target if not _matches_existing(field_name, existing.value, item.value)
            ]
            target.insert(0, item)
        else:
            if not any(_matches_existing(field_name, existing.value, item.value) for existing in target):
                target.append(item)

    def _find_grounded_applicant(passport_number: str | None, full_name: str | None, *, allow_single_empty: bool = False):
        pk = _pp_key(passport_number)
        if pk:
            matches = [
                app
                for app in merged.applicants
                if any(_pp_key(item.value) == pk for item in app.passport_number)
            ]
            if len(matches) == 1:
                return matches[0]
        mrz_name_toks = name_token_set(full_name)
        if len(mrz_name_toks) >= 2:
            name_matches = [
                app
                for app in merged.applicants
                if not app.passport_number
                and any(name_token_set(item.value) == mrz_name_toks for item in app.full_name)
            ]
            if len(name_matches) == 1:
                return name_matches[0]
            if not name_matches:
                fuzzy_matches = [
                    app
                    for app in merged.applicants
                    if not app.passport_number
                    and any(fuzzy_name_tokens_match(item.value, full_name) for item in app.full_name)
                ]
                if len(fuzzy_matches) == 1:
                    return fuzzy_matches[0]
        if (
            allow_single_empty
            and len(merged.applicants) == 1
            and not merged.applicants[0].passport_number
            and not merged.applicants[0].full_name
        ):
            return merged.applicants[0]
        return None

    valid_mrz = [r for r in (passport_results or []) if is_usable_passport_mrz(r)]
    for result in valid_mrz:
        fields = result.fields or {}
        raw_parts = [fields.get("surname"), fields.get("given_names")]
        raw_full_name = " ".join(p.strip() for p in raw_parts if p and p.strip()) or None
        full_name = normalize_full_name(raw_full_name)
        passport_number = (fields.get("document_number") or "").strip() or None

        applicant = _find_grounded_applicant(
            passport_number, full_name, allow_single_empty=(len(valid_mrz) == 1)
        )
        mrz_dob = _fmt_date(fields.get("birth_date"))
        mrz_exp = _fmt_date(fields.get("expiry_date"))
        if applicant is None and passport_number and mrz_dob:
            from difflib import SequenceMatcher

            mrz_pp_key = _pp_key(passport_number)
            mrz_fallback = []
            for cand in merged.applicants:
                dob_ok = any((item.value or "").strip() == mrz_dob for item in cand.date_of_birth)
                if not dob_ok:
                    continue
                cand_pps = [_pp_key(item.value) for item in cand.passport_number if item.value]
                if not cand_pps:
                    continue
                exp_ok = bool(mrz_exp) and any((item.value or "").strip() == mrz_exp for item in cand.passport_expiration)
                pp_close = any(
                    SequenceMatcher(None, mrz_pp_key, cp).ratio() >= (0.78 if exp_ok else 0.85)
                    or (min(len(mrz_pp_key), len(cp)) >= 7 and (mrz_pp_key.startswith(cp) or cp.startswith(mrz_pp_key)))
                    for cp in cand_pps
                )
                if pp_close:
                    mrz_fallback.append(cand)
            if len(mrz_fallback) == 1:
                applicant = mrz_fallback[0]
        if applicant is None:
            applicant = GroundedBusinessApplicant()
            merged.applicants.append(applicant)

        gender, _ = catalog_mapper.map_value("gender", fields.get("sex"))
        nationality, _ = catalog_mapper.map_value("nationality", fields.get("nationality"))
        document_code = fields.get('document_code') or None
        type_decision = catalog_mapper.map_passport_fields(fields)
        passport_types = decision_values(type_decision)
        if type_decision.status in {'UNMAPPED', 'AMBIGUOUS'} and document_code:
            merged.warnings.append(f'PASSPORT_TYPE_{type_decision.status}: page {result.page_number}; '
                f'code={document_code!r}, issuer={fields.get("issuing_country")!r}; {type_decision.matched_alias}')

        mrz_entries = [
            ("full_name", full_name, raw_full_name),
            ("date_of_birth", _fmt_date(fields.get("birth_date")), fields.get("birth_date")),
            ("gender", gender, fields.get("sex")),
            ("nationality", nationality, fields.get("nationality")),
            ("passport_number", passport_number, passport_number),
            *[("passport_type", value, document_code) for value in reversed(passport_types)],
            ("passport_expiration", _fmt_date(fields.get("expiry_date")), fields.get("expiry_date")),
        ]
        # Identity & passport fields: Passport (MRZ) wins at [0] ahead of Note
        mrz_box = _apply_bbox_padding(
            list(result.mrz_bbox) if getattr(result, "mrz_bbox", None) else None,
            getattr(result, "page_width", None),
            getattr(result, "page_height", None),
            pad_x,
            pad_y,
        )
        mrz_pw = getattr(result, "page_width", None)
        mrz_ph = getattr(result, "page_height", None)
        for field_name, val, raw_val in mrz_entries:
            if not val or not str(val).strip():
                continue
            cleaned_val = str(val).strip()
            _upsert_grounded(
                getattr(applicant, field_name),
                field_name,
                GroundedFieldValue(
                    value=cleaned_val,
                    confidence_score=minimum_score(declared_score(result, 'detector_confidence'),
                                                   declared_score(result, 'average_ocr_confidence')),
                    raw_text=(str(raw_val).strip() if raw_val else cleaned_val),
                    page=result.page_number,
                    bbox=mrz_box,
                    page_width=mrz_pw,
                    page_height=mrz_ph,
                ),
                prepend=True,
            )

    # Merge VISA_APPLICATION_FORM pages (with YOLO bbox + padding):
    # - Identity & passport fields: append AFTER Passport & Note (prepend=False)
    # - Visa request fields:        prepend AHEAD OF Note (prepend=True)
    for page in visa_form_results or []:
        extracted_items: dict[str, list[GroundedFieldValue]] = {}
        for fld in page.fields:
            app_field = VISA_FORM_TO_APPLICANT_FIELD.get(fld.field_code)
            if not app_field:
                continue
            vals = normalize_visa_form_field(
                app_field,
                fld.raw_text,
                catalog_mapper,
                format_dates_dmy=format_dates_dmy,
            )
            if not vals:
                continue
            padded_box = _apply_bbox_padding(
                list(fld.bbox) if fld.bbox else None,
                page.page_width,
                page.page_height,
                pad_x,
                pad_y,
            )
            for v in vals:
                cleaned_vf = clean_field_value(app_field, v)
                if not cleaned_vf:
                    continue
                extracted_items.setdefault(app_field, []).append(
                    GroundedFieldValue(
                        value=cleaned_vf,
                        confidence_score=minimum_score(fld.detector_confidence,
                            *(token.confidence for token in fld.tokens)) if fld.tokens else None,
                        raw_text=fld.raw_text,
                        page=page.page_number,
                        bbox=padded_box,
                        page_width=page.page_width,
                        page_height=page.page_height,
                    )
                )
        if not extracted_items.get("full_name") and not extracted_items.get("passport_number"):
            continue
        vf_pp = extracted_items["passport_number"][0].value if extracted_items.get("passport_number") else None
        vf_name = extracted_items["full_name"][0].value if extracted_items.get("full_name") else None
        vf_dob = extracted_items["date_of_birth"][0].value if extracted_items.get("date_of_birth") else None
        vf_exp = extracted_items["passport_expiration"][0].value if extracted_items.get("passport_expiration") else None
        applicant = _find_grounded_applicant(vf_pp, vf_name, allow_single_empty=False)
        if applicant is None and vf_name and vf_dob:
            from difflib import SequenceMatcher

            vf_pp_key = _pp_key(vf_pp)
            nb_matches = []
            for cand in merged.applicants:
                dob_ok = any((item.value or "").strip() == vf_dob for item in cand.date_of_birth)
                name_ok = any(fuzzy_name_tokens_match(item.value, vf_name) for item in cand.full_name)
                if not (dob_ok and name_ok):
                    continue
                cand_pps = [_pp_key(item.value) for item in cand.passport_number if item.value]
                if vf_pp_key and cand_pps:
                    if not any(SequenceMatcher(None, vf_pp_key, cp).ratio() >= 0.75 for cp in cand_pps):
                        continue
                nb_matches.append(cand)
            if len(nb_matches) == 1:
                applicant = nb_matches[0]
        if applicant is None and vf_pp and vf_dob:
            from difflib import SequenceMatcher

            vf_pp_key = _pp_key(vf_pp)
            pp_dob_matches = []
            for cand in merged.applicants:
                dob_ok = any((item.value or "").strip() == vf_dob for item in cand.date_of_birth)
                if not dob_ok:
                    continue
                cand_pps = [_pp_key(item.value) for item in cand.passport_number if item.value]
                if not cand_pps:
                    continue
                exp_ok = bool(vf_exp) and any((item.value or "").strip() == vf_exp for item in cand.passport_expiration)
                pp_close = any(
                    SequenceMatcher(None, vf_pp_key, cp).ratio() >= (0.78 if exp_ok else 0.85)
                    or (min(len(vf_pp_key), len(cp)) >= 7 and (vf_pp_key.startswith(cp) or cp.startswith(vf_pp_key)))
                    for cp in cand_pps
                )
                if pp_close:
                    pp_dob_matches.append(cand)
            if len(pp_dob_matches) == 1:
                applicant = pp_dob_matches[0]
        if applicant is None:
            applicant = GroundedBusinessApplicant()
            merged.applicants.append(applicant)
        for app_field, items in extracted_items.items():
            is_visa_req = app_field in VISA_REQUEST_FIELDS
            for item in (reversed(items) if is_visa_req else items):
                _upsert_grounded(
                    getattr(applicant, app_field),
                    app_field,
                    item,
                    prepend=is_visa_req,
                )

    return merged


def grounded_from_multi_value(
    output: MultiValueBusinessOutput,
    *,
    engine: str,
    fallback_used: bool = False,
    warnings: list[str] | None = None,
) -> GroundedBusinessOutput:
    """Wrap a non-grounded MultiValueBusinessOutput (e.g. LLM fallback) into GroundedBusinessOutput."""
    note_kwargs = {}
    for field in GroundedBusinessNote.model_fields:
        vals = [clean_field_value(field, v) for v in getattr(output.note, field) if v is not None]
        note_kwargs[field] = [GroundedFieldValue(value=v, raw_text=v) for v in vals if v]
    apps = []
    for app in output.applicants:
        app_kwargs = {}
        for field in GroundedBusinessApplicant.model_fields:
            vals = [clean_field_value(field, v) for v in getattr(app, field) if v is not None]
            app_kwargs[field] = [GroundedFieldValue(value=v, raw_text=v) for v in vals if v]
        apps.append(GroundedBusinessApplicant(**app_kwargs))
    return GroundedBusinessOutput(
        note=GroundedBusinessNote(**note_kwargs),
        applicants=apps,
        engine=engine,
        fallback_used=fallback_used,
        warnings=list(warnings or []),
    )
