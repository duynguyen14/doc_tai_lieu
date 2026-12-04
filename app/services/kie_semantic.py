"""RE v2 text contract, copied verbatim from the training export. No target labels."""

import math


def _clean_ws(s: str) -> str:
    return " ".join(s.split())


def build_re_semantic_text(record: dict, relation: dict, feats: dict) -> tuple[str, str]:
    """Build a compact semantic + layout text pair for Transformer RE."""
    ann = record["annotation"]
    text = record["input"]["text"]
    entities = {e["entity_id"]: e for e in ann["entities"]}
    subjects = {s["subject_id"]: s for s in ann["subjects"]}
    entity = entities[relation["entity_id"]]
    subject = subjects[relation["subject_id"]]
    anchors = [entities[eid] for eid in subject["anchor_entity_ids"] if eid in entities]

    ent_spans = sorted(entity["text_spans"], key=lambda s: s["start"])
    ent_start, ent_end = ent_spans[0]["start"], ent_spans[-1]["end"]
    ent_text = _clean_ws(" ".join(s["text"] for s in ent_spans))
    ent_label = "/".join(entity["labels"])

    # Pick nearest anchor to this entity
    if anchors:
        nearest_anchor = min(
            anchors,
            key=lambda a: abs(ent_start - a["text_spans"][0]["start"]),
        )
        anc_spans = sorted(nearest_anchor["text_spans"], key=lambda s: s["start"])
        anc_start, anc_end = anc_spans[0]["start"], anc_spans[-1]["end"]
        anc_text = _clean_ws(
            " / ".join(" ".join(s["text"] for s in a["text_spans"]) for a in anchors[:2])
        )
    else:
        anc_start = anc_end = -1
        anc_text = "CASE_NOTE" if subject["kind"] == "CASE" else "UNNAMED_APPLICANT"

    same_page = "yes" if feats.get("same_page", 0.0) > 0.5 else "no"
    same_row = "yes" if feats.get("same_row", 0.0) > 0.5 else "no"
    multi = "yes" if feats.get("applicants", 0.0) > math.log1p(1) else "no"
    page_delta = int(round(feats.get("page_delta", 0.0)))
    header = (
        f"field: {relation['field_key']} | subject: {subject['kind']} | "
        f"entity_label: {ent_label} | multi_applicant: {multi} | "
        f"same_page: {same_page} | same_row: {same_row} | page_delta: {page_delta} | "
        f"anchor: {anc_text} | entity: {ent_text}"
    )

    # Build marked context window(s)
    if anc_start >= 0 and abs(ent_start - anc_start) <= 320:
        w_start = max(0, min(ent_start, anc_start) - 120)
        w_end = min(len(text), max(ent_end, anc_end) + 120)
        # Insert markers from right to left so offsets stay valid
        markers = []
        if entity["entity_id"] in subject["anchor_entity_ids"]:
            markers.append((ent_start, ent_end, f"[ANCHOR_ENTITY:{ent_label}]", "[/ANCHOR_ENTITY]"))
        else:
            markers.append((anc_start, anc_end, "[ANCHOR]", "[/ANCHOR]"))
            markers.append((ent_start, ent_end, f"[ENTITY:{ent_label}]", "[/ENTITY]"))
        snippet = text[w_start:w_end]
        for ms, me, open_tag, close_tag in sorted(markers, key=lambda m: m[0], reverse=True):
            rs, re_ = max(0, ms - w_start), min(len(snippet), me - w_start)
            snippet = (
                snippet[:rs] + f" {open_tag} " + snippet[rs:re_] + f" {close_tag} " + snippet[re_:]
            )
        context = _clean_ws(snippet)
    else:
        e_w_start = max(0, ent_start - 140)
        e_w_end = min(len(text), ent_end + 140)
        e_snip = (
            text[e_w_start:ent_start]
            + f" [ENTITY:{ent_label}] "
            + text[ent_start:ent_end]
            + " [/ENTITY] "
            + text[ent_end:e_w_end]
        )
        if anc_start >= 0:
            a_w_start = max(0, anc_start - 100)
            a_w_end = min(len(text), anc_end + 100)
            a_snip = (
                text[a_w_start:anc_start]
                + " [ANCHOR] "
                + text[anc_start:anc_end]
                + " [/ANCHOR] "
                + text[anc_end:a_w_end]
            )
            context = _clean_ws(f"ANCHOR_CTX: {a_snip} || ENTITY_CTX: {e_snip}")
        else:
            context = _clean_ws(f"ENTITY_CTX: {e_snip}")

    return header, context
