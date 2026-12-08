"""Local-only CPU Applicant Role Classifier runtime and bilingual name-variant matcher.

Filters out non-applicant mentions (hosts, signatories, predecessors) before identity
resolution and RE, without touching any LLM fallback or external network.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import unicodedata
from pathlib import Path

from app.services.exceptions import ProductionExtractionError


def _strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def _name_tokens(text: str) -> list[str]:
    toks = re.findall(r"[A-Z0-9]+", _strip_accents(text).upper())
    stop = {
        "MR", "MRS", "MS", "MISS", "DR", "PROF",
        "ONG", "BA", "CO", "ANH", "CHI", "MADAME", "MONSIEUR",
    }
    filtered = [t for t in toks if t not in stop]
    return filtered or toks


def names_match_variant(a: str, b: str) -> bool:
    """True when two FULL_NAME strings refer to the same person (bilingual order or OCR typo)."""
    ka = "".join(c for c in _strip_accents(a).upper() if c.isalnum())
    kb = "".join(c for c in _strip_accents(b).upper() if c.isalnum())
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    ta, tb = _name_tokens(a), _name_tokens(b)
    if sorted(ta) == sorted(tb):
        return True
    sa, sb = " ".join(sorted(ta)), " ".join(sorted(tb))
    if len(sa) >= 6 and len(sb) >= 6:
        if difflib.SequenceMatcher(None, sa, sb).ratio() >= 0.86:
            return True
    set_a, set_b = set(ta), set(tb)
    if len(set_a & set_b) >= 2 and (set_a <= set_b or set_b <= set_a):
        return True
    return False


def distinct_name_cluster_count(names: list[str]) -> int:
    """Count distinct people among a list of name strings, merging bilingual/OCR variants."""
    clusters: list[list[str]] = []
    for name in names:
        placed = False
        for cl in clusters:
            if any(names_match_variant(name, other) for other in cl):
                cl.append(name)
                placed = True
                break
        if not placed:
            clusters.append([name])
    return len(clusters)


def build_role_input(record: dict, entity: dict, ent_label: str) -> tuple[str, str]:
    text = record["input"]["text"]
    pages = {p["page_id"]: p for p in record["input"]["pages"]}
    n_pages = max(1, len(record["input"]["pages"]))

    spans = sorted(entity["text_spans"], key=lambda s: s["start"])
    start, end = spans[0]["start"], spans[-1]["end"]
    lit = " ".join(" ".join(s["text"] for s in spans).split())

    page_ord = 1
    y_pos = 0.5
    if entity.get("ocr_spans"):
        sp0 = entity["ocr_spans"][0]
        pg = pages.get(sp0["page_id"])
        if pg:
            page_ord = int(pg.get("case_page_order", 0)) + 1
            tok = next(
                (t for t in pg["tokens"] if t["ocr_review_token_id"] == sp0["ocr_review_token_id"]),
                None,
            )
            height = pg.get("ocr_image", {}).get("height") or 0
            if tok and height:
                y_pos = ((tok["bbox"][1] + tok["bbox"][3]) / 2.0) / float(height)

    header = (
        f"entity_type: {ent_label} | page: {page_ord}/{n_pages} | "
        f"y_pos: {y_pos:.2f} | text: {lit}"
    )
    ws, we = max(0, start - 200), min(len(text), end + 200)
    ctx = (
        text[ws:start]
        + f" [ENTITY:{ent_label}] "
        + text[start:end]
        + " [/ENTITY] "
        + text[end:we]
    )
    return header, " ".join(ctx.split())


class ApplicantRoleRuntime:
    def __init__(
        self,
        directory: Path,
        torch,
        batch_size: int = 32,
        threshold_override: float | None = None,
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        cfg_path = directory / "role_config.json"
        if not cfg_path.exists():
            raise ProductionExtractionError(f"Role classifier config not found: {cfg_path}")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.max_length = int(self.config.get("max_length", 192))
        self.threshold = float(
            threshold_override if threshold_override is not None else self.config.get("threshold", 0.25)
        )
        if not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ProductionExtractionError("Invalid role classifier threshold.")
        model_dir = directory / "best_model"
        if not model_dir.exists():
            model_dir = directory
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
            .to("cpu")
            .eval()
        )

    def warmup(self) -> None:
        with self.torch.inference_mode():
            enc = self.tokenizer("entity_type: FULL_NAME", "warmup", return_tensors="pt")
            self.model(**enc)

    def filter_non_applicants(self, record: dict) -> tuple[set[str], dict[str, float]]:
        cands: list[tuple[dict, str]] = []
        for ent in record["annotation"]["entities"]:
            if not ent.get("text_spans"):
                continue
            labels = ent.get("labels", [])
            if "FULL_NAME" in labels:
                cands.append((ent, "FULL_NAME"))
            elif "PASSPORT_NUMBER" in labels:
                cands.append((ent, "PASSPORT_NUMBER"))
        if not cands:
            return set(), {}

        pairs = [build_role_input(record, ent, lbl) for ent, lbl in cands]
        probs: list[float] = []
        with self.torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                chunk = pairs[start : start + self.batch_size]
                enc = self.tokenizer(
                    [p[0] for p in chunk],
                    [p[1] for p in chunk],
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                )
                logits = self.model(**enc).logits.squeeze(-1)
                if logits.ndim == 0:
                    probs.append(float(logits.sigmoid().item()))
                else:
                    probs.extend(logits.sigmoid().tolist())

        suppressed: set[str] = set()
        scores: dict[str, float] = {}
        for (ent, _), prob in zip(cands, probs, strict=True):
            eid = ent["entity_id"]
            scores[eid] = float(prob)
            if prob < self.threshold:
                suppressed.add(eid)
        return suppressed, scores
