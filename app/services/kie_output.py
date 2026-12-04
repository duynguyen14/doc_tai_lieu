"""Provisional identities and multi-value output. No confidence winner selection."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from datetime import date

from app.schemas.production_extraction import (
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
    "date_of_birth",
    "passport_issue_date",
    "passport_expiration",
    "entry_date",
    "exit_date",
}


def literal(entity):
    return " ".join(" ".join(s["text"] for s in entity["text_spans"]).split())


def person_candidates(record):
    """Passport equality, or mutually unique same-row name/passport evidence.

    Every unmatched name remains a separate provisional person. Never merge a
    name-only person into another by RE probability or by fuzzy name matching.
    """
    entities = record["annotation"]["entities"]
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    people = {}
    for e in entities:
        if e["labels"] != ["PASSPORT_NUMBER"]:
            continue
        key = "".join(c for c in literal(e).upper() if c.isalnum())
        if key:
            people.setdefault(
                key,
                {
                    "subject_id": "person_" + str(len(people) + 1),
                    "kind": "APPLICANT",
                    "anchor_entity_ids": [],
                    "identity_status": "UNRESOLVED",
                },
            )["anchor_entity_ids"].append(e["entity_id"])
    by_id = {e["entity_id"]: e for e in entities}

    def boxes(entity):
        for s in entity["ocr_spans"]:
            p = pages[s["page_id"]]
            t = next(t for t in p["tokens"] if t["ocr_review_token_id"] == s["ocr_review_token_id"])
            yield s["page_id"], t["bbox"]

    names = [e for e in entities if e["labels"] == ["FULL_NAME"]]
    possible = defaultdict(set)
    reverse = defaultdict(set)
    for e in names:
        for key, person in people.items():
            for eid in person["anchor_entity_ids"]:
                for page, a in boxes(e):
                    for other, b in boxes(by_id[eid]):
                        overlap = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                        if page == other and overlap / max(1, min(a[3] - a[1], b[3] - b[1])) >= 0.5:
                            possible[e["entity_id"]].add((key, page))
                            reverse[key, page].add(e["entity_id"])
    for e in names:
        options = possible[e["entity_id"]]
        keys = {key for key, page in options if len(reverse[key, page]) == 1}
        if len(keys) == 1 and len({key for key, page in options}) == 1:
            people[next(iter(keys))]["anchor_entity_ids"].append(e["entity_id"])
        else:
            # The key is unique per physical mention, even for repeated names.
            people["name:" + e["entity_id"]] = {
                "subject_id": "person_" + str(len(people) + 1),
                "kind": "APPLICANT",
                "anchor_entity_ids": [e["entity_id"]],
                "identity_status": "UNRESOLVED",
            }
    return list(people.values())


def date_candidates(value):
    """Only normalize explicit complete dates. Preserve ambiguous day/month alternatives."""
    normalized = "".join(
        c for c in unicodedata.normalize("NFKD", value.casefold()) if not unicodedata.combining(c)
    )
    out = []

    def add(y, m, d):
        try:
            v = date(int(y), int(m), int(d)).isoformat()
        except ValueError:
            return
        if v not in out:
            out.append(v)

    for y, m, d in re.findall(r"\b(\d{4})\s*-\s*(\d{1,2})\s*-\s*(\d{1,2})\b", normalized):
        add(y, m, d)
    for d, m, y in re.findall(
        r"(?<!\d)(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4})(?!\d)", normalized
    ):
        add(y, m, d)
        if int(d) <= 12 and int(m) <= 12 and d != m:
            add(y, d, m)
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
                ["september", "septembre", "sep"],
                ["october", "octobre", "oct"],
                ["november", "novembre", "nov"],
                ["december", "decembre", "dec"],
            ],
            1,
        )
        for name in names
    }
    for d, m, y in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)[,\s]+(\d{4})\b", normalized):
        if m in months:
            add(y, months[m], d)
    for m, d, y in re.findall(r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?[,\s]+(\d{4})\b", normalized):
        if m in months:
            add(y, months[m], d)
    for d, m, y in re.findall(r"(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(\d{4})", normalized):
        add(y, m, d)
    return out


def build_output(record, relations, mapper):
    entities = {e["entity_id"]: e for e in record["annotation"]["entities"]}
    people = [s for s in record["annotation"]["subjects"] if s["kind"] == "APPLICANT"]
    output = MultiValueBusinessOutput(
        note=MultiValueBusinessNote(), applicants=[MultiValueBusinessApplicant() for _ in people]
    )
    destinations = {
        s["subject_id"]: (i, a) for i, (s, a) in enumerate(zip(people, output.applicants), 1)
    }
    warnings = [
        "SER_RE_EXPERIMENTAL: background/entity boundaries and cross-page associations require checking.",
        "PERSON_ROLE_UNVERIFIED: detected person candidates may include predecessors or signatories.",
        "REQUEST_TYPE_UNSUPPORTED: this checkpoint has no request-type classifier; no code was invented.",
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
            canonical, status = mapper.map_value(field, raw)
            if status == "UNMAPPED":
                canonical = None
                warnings.append(f"CATALOG_UNMAPPED: {field}={raw!r} for candidate {index}.")
            entries.append(
                {
                    "field": field,
                    "applicant_index": index,
                    "raw_value": raw,
                    "canonical_value": canonical,
                    "status": status,
                }
            )
            values = [canonical] if canonical else []
        elif field in DATE_FIELDS:
            values = date_candidates(raw)
            if not values:
                warnings.append(f"DATE_UNRESOLVED: {field}={raw!r} for candidate {index}.")
            if len(values) > 1:
                warnings.append(
                    f"DATE_AMBIGUOUS: {field}={raw!r}; all explicit interpretations retained."
                )
        else:
            values = [raw] if raw else []
        target = getattr(destination, field)
        for value in values:
            if value not in target:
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
