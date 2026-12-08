"""Resolve source records before JSON; a name mention is not a new person.

Ruled cells come from pixels, unruled rows from repeated identity columns.
Neither document names, country names nor passport formats are special-cased.
"""

from __future__ import annotations

import base64
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median


def literal(entity):
    return " ".join(" ".join(s["text"] for s in entity["text_spans"]).split())


def identity_key(value):
    return "".join(c for c in value.upper() if c.isalnum())


def entity_box(record, entity):
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    boxes = []
    for span in entity["ocr_spans"]:
        page = pages[span["page_id"]]
        token = next(
            t for t in page["tokens"] if t["ocr_review_token_id"] == span["ocr_review_token_id"]
        )
        x1, y1, x2, y2 = token["bbox"]
        length = max(1, len(token["text"]))
        boxes.append(
            (
                span["page_id"],
                x1 + (x2 - x1) * span["start"] / length,
                y1,
                x1 + (x2 - x1) * span["end"] / length,
                y2,
            )
        )
    if not boxes or len({b[0] for b in boxes}) != 1:
        return None
    return (
        boxes[0][0],
        min(b[1] for b in boxes),
        min(b[2] for b in boxes),
        max(b[3] for b in boxes),
        max(b[4] for b in boxes),
    )


def _peaks(values, threshold):
    groups = []
    for index, value in enumerate(values):
        if value < threshold:
            continue
        if not groups or index - groups[-1][-1] > 4:
            groups.append([])
        groups[-1].append(index)
    return [float(median(g)) for g in groups]


def ruled_tables(page):
    """Detect line grids in the exact OCR image, entirely in RAM."""
    import cv2
    import numpy as np

    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(page.image_base64), np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if image is None or image.shape != (page.height, page.width):
        raise ValueError("Layout image dimensions differ from OCR.")
    binary = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, page.width // 25), 1)),
    )
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, page.height // 25))),
    )
    joined = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    result = []
    for x, y, w, h, _ in stats[1:count]:
        if w < page.width * 0.25 or h < page.height * 0.10:
            continue
        xs = _peaks(np.count_nonzero(vertical[y : y + h, x : x + w], axis=0), h * 0.45)
        ys = _peaks(np.count_nonzero(horizontal[y : y + h, x : x + w], axis=1), w * 0.45)
        if len(xs) >= 3 and len(ys) >= 3:
            result.append(
                {"x": [x + v for v in xs], "y": [y + v for v in ys], "method": "RULED_GRID"}
            )
    return result


@dataclass
class IdentityResolution:
    people: list = field(default_factory=list)
    owners: dict = field(default_factory=dict)
    unresolved: list = field(default_factory=list)
    suppressed: set = field(default_factory=set)
    records: list = field(default_factory=list)


def _composite(record, fragments):
    if len(fragments) == 1:
        return fragments[0]
    fragments = sorted(
        fragments, key=lambda e: (entity_box(record, e)[2], entity_box(record, e)[1])
    )
    eid = "cell_" + "_".join(e["entity_id"] for e in fragments)
    existing = next((e for e in record["annotation"]["entities"] if e["entity_id"] == eid), None)
    if existing is not None:
        return existing
    entity = {
        "entity_id": eid,
        "labels": ["FULL_NAME"],
        "text_spans": [s for e in fragments for s in e["text_spans"]],
        "ocr_spans": [s for e in fragments for s in e["ocr_spans"]],
        "confidence": min(e.get("confidence", 1.0) for e in fragments),
        "component_entity_ids": [e["entity_id"] for e in fragments],
    }
    record["annotation"]["entities"].append(entity)
    return entity


def _inferred_grid(record, page, entities):
    """Fallback for unruled tables/lists with a repeated passport or birth column."""
    for label in ("PASSPORT_NUMBER", "DATE_OF_BIRTH"):
        anchors = [e for e in entities if e["labels"] == [label]]
        if len(anchors) < 2:
            continue
        boxes = [entity_box(record, e) for e in anchors]
        centers = sorted((b[2] + b[4]) / 2 for b in boxes)
        heights = median(b[4] - b[2] for b in boxes)
        if (
            max((b[1] + b[3]) / 2 for b in boxes) - min((b[1] + b[3]) / 2 for b in boxes)
            > page["ocr_image"]["width"] * 0.06
            or min(b - a for a, b in zip(centers, centers[1:], strict=False)) < heights * 1.5
        ):
            continue
        gaps = [b - a for a, b in zip(centers, centers[1:], strict=False)]
        ys = [
            max(0, centers[0] - gaps[0] / 2),
            *[(a + b) / 2 for a, b in zip(centers, centers[1:], strict=False)],
            min(page["ocr_image"]["height"], centers[-1] + gaps[-1] / 2),
        ]
        # Columns are entity x-clusters. They are not fixed fractions of a form.
        xs = sorted(
            (entity_box(record, e)[1] + entity_box(record, e)[3]) / 2
            for e in entities
            if e["labels"] == ["FULL_NAME"]
            and ys[0] < (entity_box(record, e)[2] + entity_box(record, e)[4]) / 2 < ys[-1]
        )
        groups = []
        for x in xs:
            if not groups or x - median(groups[-1]) > page["ocr_image"]["width"] * 0.06:
                groups.append([])
            groups[-1].append(x)
        if groups:
            centers_x = [median(g) for g in groups]
            edges = [
                0,
                *[(a + b) / 2 for a, b in zip(centers_x, centers_x[1:], strict=False)],
                page["ocr_image"]["width"],
            ]
            return [{"x": edges, "y": ys, "method": "INFERRED_RECORD_ROWS"}]
    return []


def _merge_repeated_records(record, resolution):
    """Merge exact name + unambiguous birth evidence across different pages only.

    Different passports or two rows on the same page block this inference.
    No fuzzy name matching and no model confidence winner is involved.
    """
    from app.services.kie_output import date_candidates

    by_id = {e["entity_id"]: e for e in record["annotation"]["entities"]}
    buckets = defaultdict(list)
    for person in resolution.people:
        names = {
            identity_key(literal(by_id[eid]))
            for eid in person["anchor_entity_ids"]
            if by_id[eid]["labels"] == ["FULL_NAME"]
        }
        births = set()
        for eid in person["anchor_entity_ids"]:
            if by_id[eid]["labels"] == ["DATE_OF_BIRTH"]:
                values = date_candidates(literal(by_id[eid]))
                if len(values) == 1:
                    births.add(values[0])
        if len(births) == 1:
            for name in names:
                buckets[name, next(iter(births))].append(person)
    removed = set()
    for group in buckets.values():
        group = [p for p in group if p["subject_id"] not in removed]
        if len(group) < 2:
            continue
        page_sets = [
            {
                span["page_id"]
                for eid in person["anchor_entity_ids"]
                for span in by_id[eid]["ocr_spans"]
            }
            for person in group
        ]
        all_pages = set()
        overlap = False
        for pages in page_sets:
            if all_pages & pages:
                overlap = True
            all_pages.update(pages)
        passport_keys = {
            identity_key(literal(by_id[eid]))
            for person in group
            for eid in person["anchor_entity_ids"]
            if by_id[eid]["labels"] == ["PASSPORT_NUMBER"]
        }
        if overlap or len(passport_keys) > 1:
            continue
        a = group[0]
        for b in group[1:]:
            old, new = b["subject_id"], a["subject_id"]
            a["anchor_entity_ids"].extend(
                eid for eid in b["anchor_entity_ids"] if eid not in a["anchor_entity_ids"]
            )
            a["identity_evidence"].extend(b["identity_evidence"])
            a["identity_evidence"].append({"method": "EXACT_NAME_BIRTH_ACROSS_PAGES"})
            for owners in resolution.owners.values():
                if old in owners:
                    owners.remove(old)
                    owners.add(new)
            for item in resolution.records:
                if item["subject_id"] == old:
                    item["subject_id"] = new
            removed.add(old)
    resolution.people[:] = [p for p in resolution.people if p["subject_id"] not in removed]


def resolve_identities(record, grids=None):
    result = IdentityResolution()
    entities = list(record["annotation"]["entities"])
    passport_people = {}

    def add_person(anchors, evidence):
        passports = {
            identity_key(literal(e)) for e in anchors if e["labels"] == ["PASSPORT_NUMBER"]
        }
        if len(passports) > 1:
            return None
        key = next(iter(passports), None)
        person = passport_people.get(key) if key else None
        # Two detected table regions may cover the very same physical record.
        # Shared source anchors are stronger than another layout hypothesis;
        # matching text alone (including a repeated birth date) is insufficient.
        source_ids = {e["entity_id"] for e in anchors}
        same_source = [p for p in result.people if source_ids.intersection(p["anchor_entity_ids"])]
        if len(same_source) > 1 or (
            person is not None and same_source and same_source[0] is not person
        ):
            result.unresolved.append({"reason": "CONFLICTING_SOURCE_IDENTITIES", **evidence})
            return None
        if same_source:
            person = same_source[0]
        if person is not None and key:
            by_id = {e["entity_id"]: e for e in record["annotation"]["entities"]}
            existing_keys = {
                identity_key(literal(by_id[eid]))
                for eid in person["anchor_entity_ids"]
                if by_id[eid]["labels"] == ["PASSPORT_NUMBER"]
            }
            if existing_keys and key not in existing_keys:
                result.unresolved.append({"reason": "CONFLICTING_PASSPORT_IDENTITIES", **evidence})
                return None
        if person is None:
            person = {
                "subject_id": f"person_{len(result.people) + 1}",
                "kind": "APPLICANT",
                "identity_status": "SOURCE_SUPPORTED",
                "anchor_entity_ids": [],
                "identity_evidence": [],
            }
            result.people.append(person)
        if key:
            passport_people[key] = person
        for e in anchors:
            if e["entity_id"] not in person["anchor_entity_ids"]:
                person["anchor_entity_ids"].append(e["entity_id"])
            result.owners.setdefault(e["entity_id"], set()).add(person["subject_id"])
        person["identity_evidence"].append(evidence)
        return person

    for page in record["input"]["pages"]:
        pid = page["page_id"]
        pe = [e for e in entities if (b := entity_box(record, e)) is not None and b[0] == pid]
        tables = (grids or {}).get(pid, []) or _inferred_grid(record, page, pe)
        for ti, table in enumerate(tables):
            cells = defaultdict(list)
            for e in pe:
                _, x1, y1, x2, y2 = entity_box(record, e)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                row = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(table["y"], table["y"][1:], strict=False))
                        if a < cy < b
                    ),
                    None,
                )
                col = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(table["x"], table["x"][1:], strict=False))
                        if a < cx < b
                    ),
                    None,
                )
                if row is not None and col is not None:
                    cells[row, col].append(e)
            scored = []
            for col in range(len(table["x"]) - 1):
                name_cells = [
                    [e for e in es if e["labels"] == ["FULL_NAME"]]
                    for (row, c), es in cells.items()
                    if c == col
                ]
                name_cells = [es for es in name_cells if es]
                if not name_cells:
                    continue
                mixed = sum(
                    e["labels"] != ["FULL_NAME"]
                    for (row, c), es in cells.items()
                    if c == col
                    for e in es
                )
                score = (
                    len(name_cells),
                    -mixed,
                    sum(len(literal(e)) for es in name_cells for e in es),
                )
                scored.append((score, col))
            scored.sort(reverse=True)
            if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
                continue
            name_column = scored[0][1]
            for row in range(len(table["y"]) - 1):
                row_entities = [e for (r, c), es in cells.items() if r == row for e in es]
                names = [e for e in cells[row, name_column] if e["labels"] == ["FULL_NAME"]]
                pps = [e for e in row_entities if e["labels"] == ["PASSPORT_NUMBER"]]
                births = [e for e in row_entities if e["labels"] == ["DATE_OF_BIRTH"]]
                if (
                    not names
                    or (not pps and not births)
                    or len({identity_key(literal(e)) for e in pps}) > 1
                ):
                    continue
                name = _composite(record, names)
                evidence = {
                    "page_id": pid,
                    "table": ti,
                    "row": row,
                    "name_column": name_column,
                    "method": table["method"],
                }
                person = add_person([name, *pps, *births], evidence)
                if person is None:
                    continue
                if len(names) > 1:
                    result.suppressed.update(e["entity_id"] for e in names)
                # Mentions in other columns (e.g. spouse of X) do not own this row's identity.
                result.suppressed.update(
                    e["entity_id"]
                    for e in row_entities
                    if e["labels"] == ["FULL_NAME"] and e not in names
                )
                for e in row_entities:
                    if e["entity_id"] not in result.suppressed:
                        result.owners.setdefault(e["entity_id"], set()).add(person["subject_id"])
                result.records.append(
                    {
                        **evidence,
                        "subject_id": person["subject_id"],
                        "entity_ids": [e["entity_id"] for e in row_entities],
                    }
                )

    # Individual forms/paragraphs: require a local name plus passport/birth evidence.
    for e in entities:
        if e["labels"] != ["PASSPORT_NUMBER"] or e["entity_id"] in result.owners:
            continue
        b = entity_box(record, e)
        nearby = [
            n
            for n in entities
            if n["labels"] == ["FULL_NAME"]
            and n["entity_id"] not in result.suppressed
            and n["entity_id"] not in result.owners
            and (nb := entity_box(record, n)) is not None
            and nb[0] == b[0]
            and abs((nb[2] + nb[4] - b[2] - b[4]) / 2) <= max(b[4] - b[2], nb[4] - nb[2]) * 2
        ]
        if len(nearby) == 1:
            add_person([nearby[0], e], {"page_id": b[0], "method": "LOCAL_IDENTITY_PAIR"})
        elif identity_key(literal(e)) in passport_people:
            add_person([e], {"page_id": b[0], "method": "EXACT_PASSPORT"})

    # A single form can have no recognized passport number. A unique nearby
    # name/birth pair still supplies identity evidence; a bare name does not.
    for birth in entities:
        if birth["labels"] != ["DATE_OF_BIRTH"] or birth["entity_id"] in result.owners:
            continue
        b = entity_box(record, birth)
        names = [
            n
            for n in entities
            if n["labels"] == ["FULL_NAME"]
            and n["entity_id"] not in result.owners
            and n["entity_id"] not in result.suppressed
            and (nb := entity_box(record, n)) is not None
            and nb[0] == b[0]
            and abs((nb[2] + nb[4] - b[2] - b[4]) / 2) <= max(b[4] - b[2], nb[4] - nb[2]) * 2
        ]
        if len(names) == 1:
            nbox = entity_box(record, names[0])
            competing = [
                e
                for e in entities
                if e["labels"] in (["DATE_OF_BIRTH"], ["PASSPORT_NUMBER"])
                and e["entity_id"] != birth["entity_id"]
                and (eb := entity_box(record, e)) is not None
                and eb[0] == b[0]
                and abs((eb[2] + eb[4] - nbox[2] - nbox[4]) / 2)
                <= max(eb[4] - eb[2], nbox[4] - nbox[2]) * 2
            ]
            if not competing:
                add_person([names[0], birth], {"page_id": b[0], "method": "LOCAL_NAME_BIRTH_PAIR"})

    _merge_repeated_records(record, result)
    by_id = {e["entity_id"]: e for e in record["annotation"]["entities"]}
    known_names = defaultdict(set)
    for person in result.people:
        for eid in person["anchor_entity_ids"]:
            if by_id[eid]["labels"] == ["FULL_NAME"]:
                known_names[identity_key(literal(by_id[eid]))].add(person["subject_id"])
    for e in entities:
        if e["labels"] == ["FULL_NAME"] and e["entity_id"] not in result.owners:
            # Exact repeats refer to an existing source record; they never create one.
            matches = known_names.get(identity_key(literal(e)), set())
            if len(matches) == 1 and e["entity_id"] not in result.suppressed:
                result.owners[e["entity_id"]] = set(matches)
            else:
                result.unresolved.append(
                    {
                        "entity_id": e["entity_id"],
                        "reason": "NON_IDENTITY_CELL_MENTION"
                        if e["entity_id"] in result.suppressed
                        else "NO_UNIQUE_IDENTITY_EVIDENCE",
                    }
                )
        elif e["labels"] == ["PASSPORT_NUMBER"] and e["entity_id"] not in result.owners:
            result.unresolved.append(
                {"entity_id": e["entity_id"], "reason": "NO_SUPPORTED_PERSON_RECORD"}
            )
    return result


_EXCLUSIVE_APPLICANT_FIELDS = frozenset(
    {
        "applicant.full_name",
        "applicant.passport_number",
        "applicant.date_of_birth",
        "applicant.passport_issue_date",
        "applicant.passport_expiration",
    }
)


def constrain_relations(relations, resolution):
    """Reject competing owners on person-exclusive fields while allowing shared group fields
    (e.g. visa_type, number_of_entries, entry_date, exit_date, visa collection place)."""
    grouped = defaultdict(list)
    for relation in relations:
        if (
            relation["decision"] == "LINK"
            and relation["field_key"] in _EXCLUSIVE_APPLICANT_FIELDS
        ):
            grouped[relation["entity_id"], relation["field_key"]].append(relation)
    for (eid, field_key), matches in grouped.items():
        if len({r["subject_id"] for r in matches}) > 1:
            for r in matches:
                r.update(decision="UNRESOLVED", evidence="COMPETING_PERSON_OWNERS")
            resolution.unresolved.append(
                {
                    "entity_id": eid,
                    "field_key": field_key,
                    "reason": "COMPETING_PERSON_OWNERS",
                    "subject_ids": [r["subject_id"] for r in matches],
                }
            )
    return relations
