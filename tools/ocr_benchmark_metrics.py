"""Deterministic OCR evaluation against reviewed text/bboxes (no fuzzy correction)."""

from __future__ import annotations

import math
import unicodedata


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def distance(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def area(bounds) -> float:
    return max(0, bounds[2] - bounds[0]) * max(0, bounds[3] - bounds[1])


def intersection(a, b) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b) -> float:
    overlap = intersection(a, b)
    return overlap / max(1, area(a) + area(b) - overlap)


def evaluate(page: dict, predictions: list[dict]) -> dict:
    truth = page["tokens"]
    kept, ignored = [], 0
    for pred in predictions:
        bounds = pred["bbox"]
        if not any(intersection(bounds, token["bbox"]) for token in truth) and any(
            intersection(bounds, region) / max(1, area(bounds)) >= 0.5
            for region in page.get("ignore_boxes", [])
        ):
            ignored += 1
        else:
            kept.append(pred)
    groups = [[] for _ in truth]
    extra = []
    for pred in kept:
        candidates = [
            (iou(pred["bbox"], token["bbox"]), index)
            for index, token in enumerate(truth)
            if intersection(pred["bbox"], token["bbox"])
            / max(1, min(area(pred["bbox"]), area(token["bbox"])))
            >= 0.5
        ]
        if candidates:
            groups[max(candidates)[1]].append(pred)
        else:
            extra.append(pred)
    errors, chars, char_errors, words, word_errors, exact, covered, digit_exact, digit_total = (
        [],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    for token, group in zip(truth, groups, strict=True):
        expected = normalize(token["text"])
        actual = normalize(
            " ".join(p["text"] for p in sorted(group, key=lambda p: (p["bbox"][1], p["bbox"][0])))
        )
        chars += len(expected)
        char_errors += distance(expected, actual)
        words += len(expected.split())
        word_errors += distance(expected.split(), actual.split())
        exact += expected == actual
        covered += bool(group)
        if any(c.isdigit() for c in expected):
            digit_total += 1
            digit_exact += expected == actual
        if expected != actual:
            errors.append({"bbox": token["bbox"], "expected": expected, "actual": actual})
    # Extra predictions are insertions, not silently discarded for a better CER.
    char_errors += sum(len(normalize(p["text"])) for p in extra)
    word_errors += sum(len(normalize(p["text"]).split()) for p in extra)
    edges = sorted(
        [
            (iou(p["bbox"], t["bbox"]), pi, ti)
            for pi, p in enumerate(kept)
            for ti, t in enumerate(truth)
            if iou(p["bbox"], t["bbox"]) >= 0.5
        ],
        reverse=True,
    )
    used_pred, used_gt = set(), set()
    for _, pi, ti in edges:
        if pi not in used_pred and ti not in used_gt:
            used_pred.add(pi)
            used_gt.add(ti)
    return {
        "gt_segments": len(truth),
        "predicted_segments": len(kept),
        "ignored_predictions": ignored,
        "matched_iou50": len(used_gt),
        "spatially_covered_segments": covered,
        "exact_segments": exact,
        "digit_segments": digit_total,
        "exact_digit_segments": digit_exact,
        "reference_chars": chars,
        "char_errors": char_errors,
        "reference_words": words,
        "word_errors": word_errors,
        "cer": char_errors / max(1, chars),
        "wer": word_errors / max(1, words),
        "unmatched_predictions": len(extra),
        "errors": errors,
    }


def aggregate(scores: list[dict]) -> dict:
    keys = [
        "gt_segments",
        "predicted_segments",
        "matched_iou50",
        "spatially_covered_segments",
        "exact_segments",
        "digit_segments",
        "exact_digit_segments",
        "reference_chars",
        "char_errors",
        "reference_words",
        "word_errors",
        "unmatched_predictions",
    ]
    totals = {key: sum(score[key] for score in scores) for key in keys}
    totals.update(
        cer=totals["char_errors"] / max(1, totals["reference_chars"]),
        wer=totals["word_errors"] / max(1, totals["reference_words"]),
        reviewed_segment_exact_rate=totals["exact_segments"] / max(1, totals["gt_segments"]),
        digit_segment_exact_rate=totals["exact_digit_segments"] / max(1, totals["digit_segments"]),
        spatial_gt_coverage=totals["spatially_covered_segments"] / max(1, totals["gt_segments"]),
        diagnostic_iou50_precision=totals["matched_iou50"] / max(1, totals["predicted_segments"]),
        diagnostic_iou50_recall=totals["matched_iou50"] / max(1, totals["gt_segments"]),
    )
    return totals


def latency(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    import statistics

    ordered = sorted(values)
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "p50_ms": statistics.median(values),
        "p95_ms": ordered[max(0, math.ceil(len(values) * 0.95) - 1)],
        "max_ms": max(values),
    }
