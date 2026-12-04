"""Local-only CPU SER + RE experimental runtime. No LLM fallback or downloads."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass

from app.services.exceptions import ProductionExtractionError
from app.services.kie_features import relation_features
from app.services.kie_output import FIELD_LABELS, build_output, person_candidates


@dataclass
class KieResult:
    output: object
    catalog_report: object
    warnings: list[str]
    timings: dict
    debug: dict


class CpuKieRuntime:
    device = "cpu"

    def __init__(self, settings):
        from app.assets import validate_assets

        validate_assets(settings, "extraction")
        import torch
        from torch import nn
        from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

        self.settings = settings
        self.model_dir = settings.resolve_project_path(settings.cpu_ser_model_dir)
        self.re_dir = settings.resolve_project_path(settings.cpu_re_model_dir)
        self.torch = torch
        torch.set_num_threads(settings.cpu_kie_threads)
        self.processor = LayoutLMv3Processor.from_pretrained(
            self.model_dir, apply_ocr=False, local_files_only=True
        )
        self.ser = (
            LayoutLMv3ForTokenClassification.from_pretrained(self.model_dir, local_files_only=True)
            .to("cpu")
            .eval()
        )
        self.labels = {int(k): v for k, v in self.ser.config.id2label.items()}
        if "O" not in self.labels.values() or not {"B-FULL_NAME", "B-PASSPORT_NUMBER"} <= set(
            self.labels.values()
        ):
            raise ProductionExtractionError(
                "SER checkpoint does not contain the required business BIO labels."
            )
        self.config = json.loads((self.re_dir / "config.json").read_text(encoding="utf-8"))
        if self.config.get("architecture") != "source_feature_mlp_64_16":
            raise ProductionExtractionError("Unsupported RE feature/model contract.")
        features = self.config["features"]
        if len(features) != len(self.config["mean"]) or len(features) != len(self.config["std"]):
            raise ProductionExtractionError("RE feature scaler dimensions differ.")
        if (
            not 0 <= self.config["threshold"] <= 1
            or any(not math.isfinite(s) or s <= 0 for s in self.config["std"])
            or any(not math.isfinite(m) for m in self.config["mean"])
        ):
            raise ProductionExtractionError("Invalid RE scaler/threshold.")
        self.re = nn.Sequential(
            nn.Linear(len(features), 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.re.load_state_dict(
            torch.load(self.re_dir / "model.pt", map_location="cpu", weights_only=True)
        )
        self.re.eval()
        self.mean = torch.tensor(self.config["mean"], dtype=torch.float32)
        self.std = torch.tensor(self.config["std"], dtype=torch.float32)

    def warmup(self):
        from PIL import Image
        import base64, hashlib
        from app.schemas.production_extraction import KieOcrPage, KieOcrToken

        with Image.new("RGB", (100, 60), "white") as image:
            b = io.BytesIO()
            image.save(b, format="PNG")
            raw = b.getvalue()
        page = KieOcrPage(
            page_number=1,
            page_type="WARMUP",
            width=100,
            height=60,
            image_base64=base64.b64encode(raw).decode(),
            image_sha256=hashlib.sha256(raw).hexdigest(),
            tokens=[
                KieOcrToken(id="warmup", order=0, text="warmup", bbox=(1, 1, 80, 40), confidence=1)
            ],
        )
        self._predict_page(page)
        with self.torch.inference_mode():
            self.re(self.torch.zeros((1, len(self.config["features"]))))

    def _predict_page(self, page):
        from PIL import Image

        words = []
        boxes = []
        refs = []
        for token in sorted(page.tokens, key=lambda t: t.order):
            x1, y1, x2, y2 = token.bbox
            if not (0 <= x1 < x2 <= page.width and 0 <= y1 < y2 <= page.height):
                raise ProductionExtractionError("KIE token bbox is outside its OCR image.")
            for match in re.finditer(r"\S+", token.text):
                start, end = match.span()
                length = len(token.text)
                left = min(x2 - 1, x1 + math.floor((x2 - x1) * start / length))
                right = max(left + 1, min(x2, x1 + math.ceil((x2 - x1) * end / length)))
                box = [
                    max(0, min(999, round(left * 1000 / page.width))),
                    max(0, min(999, round(y1 * 1000 / page.height))),
                    min(1000, round(right * 1000 / page.width)),
                    min(1000, round(y2 * 1000 / page.height)),
                ]
                box[2] = max(box[0] + 1, box[2])
                box[3] = max(box[1] + 1, box[3])
                words.append(match.group())
                boxes.append(box)
                refs.append((token.id, start, end))
        if not words:
            return [], [], [], []
        raw = base64.b64decode(page.image_base64, validate=True)
        if hashlib.sha256(raw).hexdigest() != page.image_sha256:
            raise ProductionExtractionError("KIE image hash mismatch.")
        with Image.open(io.BytesIO(raw)) as source:
            if source.size != (page.width, page.height):
                raise ProductionExtractionError("KIE image dimensions differ.")
            image = source.convert("RGB")
            try:
                encoded = self.processor(
                    images=image,
                    text=words,
                    boxes=boxes,
                    padding="max_length",
                    truncation=True,
                    max_length=512,
                    return_overflowing_tokens=True,
                    return_tensors="pt",
                )
            finally:
                image.close()
        torch = self.torch
        inputs = {
            k: v
            for k, v in encoded.items()
            if k in {"input_ids", "attention_mask", "bbox", "pixel_values", "token_type_ids"}
        }
        pixels = inputs["pixel_values"]
        if isinstance(pixels, list):
            pixels = torch.stack(pixels)
        if pixels.ndim == 3:
            pixels = pixels.unsqueeze(0)
        chunks = encoded["input_ids"].shape[0]
        if pixels.shape[0] == 1 and chunks > 1:
            pixels = pixels.repeat(chunks, 1, 1, 1)
        inputs["pixel_values"] = pixels
        with torch.inference_mode():
            prob = self.ser(**inputs).logits.float().softmax(-1)
            conf, pred = prob.max(-1)
            conf = conf.tolist()
            pred = pred.tolist()
        by_word = {}
        for chunk in range(chunks):
            previous = None
            for pos, w in enumerate(encoded.word_ids(batch_index=chunk)):
                if w is None or w == previous:
                    previous = w
                    continue
                previous = w
                if w not in by_word or conf[chunk][pos] > by_word[w][1]:
                    by_word[w] = (self.labels[pred[chunk][pos]], conf[chunk][pos])
        if len(by_word) != len(words):
            raise ProductionExtractionError("SER overflow lost OCR words.")
        return (
            words,
            refs,
            [
                by_word[i][0]
                if by_word[i][1] >= self.settings.cpu_kie_entity_min_confidence
                else "O"
                for i in range(len(words))
            ],
            [by_word[i][1] for i in range(len(words))],
        )

    def _entities(self, pages, request_id):
        text = ""
        source_pages = []
        entities = []
        word_count = 0
        for sequence, page in enumerate(pages, 1):
            text += f"[PAGE {page.page_number}]\n[TYPE: {page.page_type}]\n[ROLE: NOTE]\n[TEXT]\n"
            offsets = {}
            tokens = {t.id: t for t in page.tokens}
            for token in sorted(page.tokens, key=lambda t: t.order):
                if token.id in offsets:
                    raise ProductionExtractionError("Duplicate OCR token ID.")
                offsets[token.id] = len(text)
                text += token.text + "\n"
            pid = f"page_{page.page_number}"
            source_pages.append(
                {
                    "page_id": pid,
                    "case_page_order": sequence,
                    "ocr_image": {"width": page.width, "height": page.height},
                    "tokens": [
                        {"ocr_review_token_id": t.id, "text": t.text, "bbox": list(t.bbox)}
                        for t in page.tokens
                    ],
                }
            )
            words, refs, labels, conf = self._predict_page(page)
            word_count += len(words)
            groups = []
            current = []
            kind = None
            for i, label in enumerate(labels):
                if label == "O" or not re.fullmatch(r"[BI]-[A-Z][A-Z_0-9]*", label):
                    if current:
                        groups.append((kind, current))
                        current = []
                    kind = None
                    continue
                prefix, next_kind = label.split("-", 1)
                if current and (prefix == "B" or next_kind != kind):
                    groups.append((kind, current))
                    current = []
                kind = next_kind
                current.append(i)
            if current:
                groups.append((kind, current))
            for label, indices in groups:
                spans = []
                for i in indices:
                    token, start, end = refs[i]
                    if spans and spans[-1][0] == token and spans[-1][2] <= start:
                        spans[-1] = (token, spans[-1][1], end)
                    else:
                        spans.append((token, start, end))
                entities.append(
                    {
                        "entity_id": "e_" + str(len(entities) + 1),
                        "labels": [label],
                        "text_spans": [
                            {
                                "start": offsets[t] + start,
                                "end": offsets[t] + end,
                                "text": tokens[t].text[start:end],
                            }
                            for t, start, end in spans
                        ],
                        "ocr_spans": [
                            {
                                "page_id": pid,
                                "ocr_review_token_id": t,
                                "start": start,
                                "end": end,
                                "text": tokens[t].text[start:end],
                            }
                            for t, start, end in spans
                        ],
                        "confidence": min(conf[i] for i in indices),
                    }
                )
        return {
            "source": {"case_id": request_id},
            "input": {"text": text, "pages": source_pages},
            "annotation": {"entities": entities, "subjects": []},
        }, word_count

    def extract(self, ocr, request_id, mapper):
        if not ocr.kie_pages and ocr.reconstructed_text.strip():
            raise ProductionExtractionError(
                "OCR did not return KIE inputs. Update/restart the private OCR service."
            )
        if len({p.page_number for p in ocr.kie_pages}) != len(ocr.kie_pages):
            raise ProductionExtractionError("Duplicate KIE page numbers.")
        start = time.perf_counter()
        record, word_count = self._entities(ocr.kie_pages, request_id)
        ser_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        people = person_candidates(record)
        if len(people) > self.settings.cpu_kie_max_person_candidates:
            raise ProductionExtractionError(
                "SER produced too many provisional people; no candidates were silently discarded."
            )
        case = {
            "subject_id": request_id,
            "kind": "CASE",
            "anchor_entity_ids": [],
            "identity_status": "CONFIRMED",
        }
        record["annotation"]["subjects"] = [case, *people]
        person_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        relations = []
        features = []
        for subject in record["annotation"]["subjects"]:
            for entity in record["annotation"]["entities"]:
                for field, label in FIELD_LABELS.items():
                    if label not in entity["labels"] or field.startswith("note.") != (
                        subject["kind"] == "CASE"
                    ):
                        continue
                    rel = {
                        "subject_id": subject["subject_id"],
                        "entity_id": entity["entity_id"],
                        "field_key": field,
                    }
                    if len(relations) >= self.settings.cpu_kie_max_relation_candidates:
                        raise ProductionExtractionError(
                            "Too many RE candidates; no relations were silently discarded."
                        )
                    feat = relation_features(record, rel)
                    features.append([feat.get(k, 0.0) for k in self.config["features"]])
                    relations.append(rel)
        if features:
            torch = self.torch
            with torch.inference_mode():
                x = (torch.tensor(features, dtype=torch.float32) - self.mean) / self.std
                scores = self.re(x).squeeze(-1).sigmoid().tolist()
            subjects = {s["subject_id"]: s for s in record["annotation"]["subjects"]}
            for rel, score in zip(relations, scores, strict=True):
                is_anchor = rel["entity_id"] in subjects[rel["subject_id"]]["anchor_entity_ids"]
                rel.update(
                    score=score,
                    decision="LINK"
                    if is_anchor or score >= self.config["threshold"]
                    else "NO_LINK",
                    evidence="IDENTITY_ANCHOR" if is_anchor else "RE_BASELINE",
                )
        re_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        output, report, warnings = build_output(record, relations, mapper)
        mapping_ms = (time.perf_counter() - start) * 1000
        return KieResult(
            output,
            report,
            warnings,
            {
                "ser_ms": ser_ms,
                "person_candidates_ms": person_ms,
                "re_ms": re_ms,
                "mapping_ms": mapping_ms,
            },
            {
                "runtime": "cpu",
                "checkpoint_quality": "EXPERIMENTAL_SILVER",
                "word_count": word_count,
                "entities": record["annotation"]["entities"],
                "person_candidates": people,
                "relations": relations,
                "relation_threshold": self.config["threshold"],
                "request_type_supported": False,
            },
        )
