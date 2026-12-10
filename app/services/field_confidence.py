"""Uncalibrated min of applicable model scores; rules never contribute fake 1.0."""

from __future__ import annotations

import math


def minimum_score(*scores) -> float | None:
    if not scores:
        return None
    values = []
    for score in scores:
        if score is None or isinstance(score, bool):
            return None
        try:
            value = float(score)
        except (ValueError, TypeError):
            return None
        if not math.isfinite(value) or not 0 <= value <= 1:
            return None
        values.append(value)
    return round(min(values), 6)


def entity_confidence(entity, relation, token_scores) -> float | None:
    spans = entity.get("ocr_spans") or []
    if not spans:
        return None
    scores = [entity.get("confidence")]
    scores.extend(
        token_scores.get((span.get("page_id"), span.get("ocr_review_token_id"))) for span in spans
    )
    evidence = relation.get("evidence")
    if evidence in {"RE_MODEL", "POINTER_2D", "POINTER_2D_SHARED"}:
        scores.append(relation.get("score"))
    elif evidence not in {
        "CASE_ENTITY",
        "POINTER_2D_ANCHOR",
        "SOURCE_IDENTITY_RECORD",
        "DIRECT_CASE_FIELD",
        "SINGLE_MRZ_APPLICANT_FALLBACK",
    }:
        # Unknown provenance (including an unretained identity-model score)
        # cannot be treated as a certainty or silently omitted.
        return None
    if "role_confidence" in relation:
        scores.append(relation["role_confidence"])
    return minimum_score(*scores)


def declared_score(model, field):
    supplied = getattr(model, "model_fields_set", None)
    if supplied is not None and field not in supplied:
        return None
    return getattr(model, field, None)
