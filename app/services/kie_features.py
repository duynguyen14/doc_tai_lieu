"""RE feature contract copied from tailieu 4a55a43; keep aligned with trained model."""

import hashlib
import math
import re


def relation_features(record, relation):
    """Source geometry/context only, never relation decisions or normalized target values."""
    ann, text = record["annotation"], record["input"]["text"]
    entities = {e["entity_id"]: e for e in ann["entities"]}
    subjects = {s["subject_id"]: s for s in ann["subjects"]}
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    entity, subject = entities[relation["entity_id"]], subjects[relation["subject_id"]]
    anchors = [entities[eid] for eid in subject["anchor_entity_ids"]]
    start = entity["text_spans"][0]["start"]
    features = {
        "field=" + relation["field_key"]: 1.0,
        "subject=" + subject["kind"]: 1.0,
        "anchor_self": float(entity["entity_id"] in subject["anchor_entity_ids"]),
        "entity_fragments": math.log1p(len(entity["text_spans"])),
        "entity_length": math.log1p(sum(s["end"] - s["start"] for s in entity["text_spans"])),
        "applicants": math.log1p(sum(s["kind"] == "APPLICANT" for s in ann["subjects"])),
    }
    features.update({"label=" + label: 1.0 for label in entity["labels"]})
    distances = [(start - a["text_spans"][0]["start"]) for a in anchors]
    nearest = min(distances, key=abs) if distances else len(text)
    features["anchor_text_distance"] = math.log1p(abs(nearest)) / 10
    features["anchor_precedes"] = float(nearest >= 0)

    def geometry(e):
        result = []
        for span in e["ocr_spans"]:
            p = pages[span["page_id"]]
            token = next(
                t for t in p["tokens"] if t["ocr_review_token_id"] == span["ocr_review_token_id"]
            )
            x1, y1, x2, y2 = token["bbox"]
            result.append(
                (
                    p["case_page_order"],
                    (x1 + x2) / 2 / p["ocr_image"]["width"],
                    (y1 + y2) / 2 / p["ocr_image"]["height"],
                )
            )
        return result

    eg = geometry(entity)
    ag = [g for a in anchors for g in geometry(a)]
    pairs = [(e[0] - a[0], e[1] - a[1], e[2] - a[2]) for e in eg for a in ag]
    delta = (
        min(pairs, key=lambda d: 3 * abs(d[0]) + abs(d[1]) + abs(d[2]))
        if pairs
        else (20.0, 0.0, 0.0)
    )
    for name, value in zip(("page_delta", "x_delta", "y_delta"), delta):
        features[name] = float(value)
    features["same_page"] = float(bool(pairs) and delta[0] == 0)
    features["same_row"] = float(bool(pairs) and delta[0] == 0 and abs(delta[2]) < 0.025)
    # Hashed local source context is a feature, not an inferred label. Replacing
    # digits reduces memorization of passport/date values across training rows.
    context = re.sub(r"\d", "#", text[max(0, start - 100) : start + 120].casefold())
    for word in re.findall(r"\w+", context):
        bucket = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % 128
        key = f"context_{bucket}"
        features[key] = features.get(key, 0.0) + 0.1
    return features
