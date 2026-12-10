"""Local-only CPU SER + RE experimental runtime. No LLM fallback or downloads."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
import time
from dataclasses import dataclass

from app.services.exceptions import ProductionExtractionError
from app.services.kie_features import relation_features
from app.services.kie_identity import constrain_relations, resolve_identities, ruled_tables
from app.services.kie_output import FIELD_LABELS, build_grounded_output, build_output
from app.services.kie_relation import RelationRuntime, discover_identity_records
from app.services.kie_role import ApplicantRoleRuntime


_DATE_ENTITY_LABELS = frozenset(
    {
        "NOTE_ISSUE_DATE",
        "DATE_OF_BIRTH",
        "PASSPORT_ISSUE_DATE",
        "PASSPORT_EXPIRATION",
        "ENTRY_DATE",
        "EXIT_DATE",
    }
)
_RE_DM_PREFIX = re.compile(r"^\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]?$")
_RE_D_PREFIX = re.compile(r"^\d{1,2}\s*[/.-]$")
_RE_YM_PREFIX = re.compile(r"^(?:19|20)\d{2}\s*[/.-]\s*\d{1,2}\s*[/.-]$")
_RE_TEXT_DM_PREFIX = re.compile(
    r"^(?:\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-zÀ-ỹ.]+|[A-Za-zÀ-ỹ.]+\s+\d{1,2}(?:st|nd|rd|th)?),?$"
)
_RE_YEAR_SUFFIX = re.compile(r"^[/.-]?\s*(?:19|20)\d{2}$")
_RE_MY_SUFFIX = re.compile(r"^\d{1,2}\s*[/.-]\s*(?:19|20)\d{2}$")
_RE_DAY_SUFFIX = re.compile(r"^\d{1,2}$")


def _entity_page_bbox(
    entity: dict, tok_maps: dict[str, dict[str, dict]]
) -> tuple[str | None, tuple[int, int, int, int] | None]:
    spans = entity.get("ocr_spans") or []
    if not spans:
        return None, None
    pid = spans[0].get("page_id")
    tmap = tok_maps.get(pid or "")
    if not tmap:
        return pid, None
    boxes = []
    for sp in spans:
        if sp.get("page_id") != pid:
            continue
        tok = tmap.get(sp.get("ocr_review_token_id"))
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
        return pid, None
    return pid, (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _stitch_split_date_entities(record: dict) -> None:
    """Merge vertically wrapped table-cell date fragments (e.g. '05/11/' + '1995' below it)."""
    entities = record.get("annotation", {}).get("entities", [])
    if not entities:
        return
    pages = record.get("input", {}).get("pages", [])
    tok_maps = {
        p["page_id"]: {t["ocr_review_token_id"]: t for t in p.get("tokens", [])}
        for p in pages
    }
    geom = {}
    for e in entities:
        geom[e["entity_id"]] = _entity_page_bbox(e, tok_maps)

    def _ent_text(e: dict) -> str:
        return " ".join(" ".join(s.get("text", "") for s in e.get("text_spans", [])).split())

    def _needed_suffix_regex(text: str):
        if _RE_DM_PREFIX.fullmatch(text):
            return _RE_YEAR_SUFFIX
        if _RE_D_PREFIX.fullmatch(text):
            return _RE_MY_SUFFIX
        if _RE_YM_PREFIX.fullmatch(text):
            return _RE_DAY_SUFFIX
        if _RE_TEXT_DM_PREFIX.fullmatch(text):
            return _RE_YEAR_SUFFIX
        return None

    consumed_ids: set[str] = set()
    used_tok_keys: set[tuple[str, str]] = {
        (sp.get("page_id", ""), sp.get("ocr_review_token_id", ""))
        for e in entities
        for sp in e.get("ocr_spans", [])
    }

    for ent in entities:
        eid = ent["entity_id"]
        if eid in consumed_ids:
            continue
        if not any(lbl in _DATE_ENTITY_LABELS for lbl in ent.get("labels", [])):
            continue
        text = _ent_text(ent)
        suffix_re = _needed_suffix_regex(text)
        if suffix_re is None:
            continue
        pid, box = geom.get(eid, (None, None))
        if not pid or box is None:
            continue
        px1, py1, px2, py2 = box
        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)
        pcx = (px1 + px2) * 0.5
        max_dy = max(ph * 2.8, 70.0)
        max_dx = max(pw * 1.1, 60.0)

        # 1. Prefer stitching with another date entity directly below in the same column
        best_cand = None
        best_dist = float("inf")
        for cand in entities:
            cid = cand["entity_id"]
            if cid == eid or cid in consumed_ids:
                continue
            if not any(lbl in _DATE_ENTITY_LABELS for lbl in cand.get("labels", [])):
                continue
            cpid, cbox = geom.get(cid, (None, None))
            if cpid != pid or cbox is None:
                continue
            ctext = _ent_text(cand)
            if not suffix_re.fullmatch(ctext):
                continue
            cx1, cy1, cx2, cy2 = cbox
            dy = cy1 - py2
            if dy < -0.35 * ph or dy > max_dy:
                continue
            overlap_x = min(px2, cx2) - max(px1, cx1)
            ccx = (cx1 + cx2) * 0.5
            dx = abs(ccx - pcx)
            if overlap_x <= 0 and dx > max_dx:
                continue
            dist = max(0.0, dy) + 0.5 * dx
            if dist < best_dist:
                best_dist = dist
                best_cand = cand

        if best_cand is not None:
            ent["text_spans"].extend(best_cand.get("text_spans", []))
            ent["ocr_spans"].extend(best_cand.get("ocr_spans", []))
            ent["confidence"] = min(
                float(ent.get("confidence", 1.0)),
                float(best_cand.get("confidence", 1.0)),
            )
            consumed_ids.add(best_cand["entity_id"])
            continue

        # 2. Fallback: check raw un-labeled OCR token directly below (when SER tagged year as O)
        best_tok = None
        best_dist = float("inf")
        for tid, tok in tok_maps.get(pid, {}).items():
            if (pid, tid) in used_tok_keys:
                continue
            ttext = str(tok.get("text", "")).strip()
            if not suffix_re.fullmatch(ttext):
                continue
            tx1, ty1, tx2, ty2 = tok["bbox"]
            dy = ty1 - py2
            if dy < -0.35 * ph or dy > max_dy:
                continue
            overlap_x = min(px2, tx2) - max(px1, tx1)
            tcx = (tx1 + tx2) * 0.5
            dx = abs(tcx - pcx)
            if overlap_x <= 0 and dx > max_dx:
                continue
            dist = max(0.0, dy) + 0.5 * dx
            if dist < best_dist:
                best_dist = dist
                best_tok = (tid, tok, ttext)

        if best_tok is not None:
            tid, tok, ttext = best_tok
            raw_tok_text = str(tok.get("text", ""))
            s0 = raw_tok_text.find(ttext)
            s0 = max(0, s0)
            s1 = s0 + len(ttext)
            last_end = ent["text_spans"][-1]["end"] if ent.get("text_spans") else 0
            ent["text_spans"].append({"start": last_end, "end": last_end + len(ttext), "text": ttext})
            ent["ocr_spans"].append(
                {
                    "page_id": pid,
                    "ocr_review_token_id": tid,
                    "start": s0,
                    "end": s1,
                    "text": ttext,
                }
            )
            used_tok_keys.add((pid, tid))

    if consumed_ids:
        record["annotation"]["entities"] = [
            e for e in entities if e["entity_id"] not in consumed_ids
        ]


def _apply_cpu_affinity(core_spec: str | None) -> None:
    if not core_spec:
        return
    import os

    if not hasattr(os, "sched_setaffinity"):
        return
    cores: set[int] = set()
    for part in core_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cores.update(range(int(lo), int(hi) + 1))
        else:
            cores.add(int(part))
    if cores:
        try:
            os.sched_setaffinity(0, cores)
        except OSError:
            pass


@dataclass
class KieResult:
    output: object
    catalog_report: object
    warnings: list[str]
    timings: dict
    debug: dict
    grounded: object | None = None


class CpuKieRuntime:
    device = "cpu"

    def __init__(self, settings):
        from app.assets import validate_assets

        validate_assets(settings, "extraction")
        import torch
        from transformers import AutoConfig, LayoutLMv3ForTokenClassification, LayoutLMv3Processor

        self.settings = settings
        self.model_dir = settings.resolve_project_path(settings.cpu_ser_model_dir)
        self.re_dir = settings.resolve_project_path(settings.cpu_re_model_dir)
        self.torch = torch
        _apply_cpu_affinity(settings.cpu_kie_cpu_cores)
        self.ser_threads = settings.cpu_ser_threads or settings.cpu_kie_threads
        self.re_threads = settings.cpu_re_threads or settings.cpu_kie_threads
        self.role_threads = settings.cpu_role_threads or settings.cpu_kie_threads
        torch.set_num_threads(self.re_threads)
        try:
            torch.set_num_interop_threads(settings.cpu_kie_interop_threads)
        except RuntimeError:
            pass
        self.processor = LayoutLMv3Processor.from_pretrained(
            self.model_dir, apply_ocr=False, local_files_only=True
        )
        self.ser = None
        self.ser_ov_compiled = None
        self.ser_engine = settings.cpu_ser_engine
        ov_xml = None
        if settings.cpu_ser_engine == "openvino":
            if settings.cpu_ser_openvino_xml is not None:
                ov_xml = settings.resolve_project_path(settings.cpu_ser_openvino_xml)
            elif (self.model_dir / "openvino" / "model.xml").exists():
                ov_xml = self.model_dir / "openvino" / "model.xml"
            elif (self.model_dir / "model.xml").exists():
                ov_xml = self.model_dir / "model.xml"
        if ov_xml is not None and ov_xml.exists():
            import openvino as ov

            ser_cfg = AutoConfig.from_pretrained(self.model_dir, local_files_only=True)
            self.labels = {int(k): v for k, v in ser_cfg.id2label.items()}
            core = ov.Core()
            self.ser_ov_compiled = core.compile_model(
                str(ov_xml),
                "CPU",
                {
                    "INFERENCE_NUM_THREADS": self.ser_threads,
                    "PERFORMANCE_HINT": "LATENCY",
                },
            )
            self.ser_engine = "openvino"
        else:
            self.ser = (
                LayoutLMv3ForTokenClassification.from_pretrained(
                    self.model_dir, local_files_only=True
                )
                .to("cpu")
                .eval()
            )
            self.labels = {int(k): v for k, v in self.ser.config.id2label.items()}
            self.ser_engine = "pytorch"
        if "O" not in self.labels.values() or not {"B-FULL_NAME", "B-PASSPORT_NUMBER"} <= set(
            self.labels.values()
        ):
            raise ProductionExtractionError(
                "SER checkpoint does not contain the required business BIO labels."
            )
        self.re = RelationRuntime(self.re_dir, torch, settings.cpu_kie_re_batch_size)
        self.config = self.re.config
        self.role = None
        if settings.cpu_role_model_dir is not None:
            role_dir = settings.resolve_project_path(settings.cpu_role_model_dir)
            self.role = ApplicantRoleRuntime(
                role_dir,
                torch,
                batch_size=max(16, settings.cpu_kie_re_batch_size),
                threshold_override=settings.cpu_role_threshold,
            )

    def warmup(self):
        import base64
        import hashlib

        from PIL import Image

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
        self.re.warmup()
        if self.role is not None:
            self.role.warmup()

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
                    padding=True,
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
        if self.ser_ov_compiled is not None:
            import numpy as np

            req = self.ser_ov_compiled.create_infer_request()
            conf = []
            pred = []
            in_ids = inputs["input_ids"].numpy().astype(np.int64)
            in_mask = inputs["attention_mask"].numpy().astype(np.int64)
            in_bbox = inputs["bbox"].numpy().astype(np.int64)
            in_pix = inputs["pixel_values"].numpy().astype(np.float32)
            for c in range(chunks):
                logits = req.infer(
                    {
                        "input_ids": in_ids[c : c + 1],
                        "attention_mask": in_mask[c : c + 1],
                        "bbox": in_bbox[c : c + 1],
                        "pixel_values": in_pix[c : c + 1],
                    }
                )[0][0]
                logits_t = torch.from_numpy(logits).float()
                prob_c = logits_t.softmax(-1)
                c_val, p_val = prob_c.max(-1)
                conf.append(c_val.tolist())
                pred.append(p_val.tolist())
        else:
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
                    "page_transform": {
                        "original_width": getattr(page, "original_width", None) or page.width,
                        "original_height": getattr(page, "original_height", None) or page.height,
                        "rotation_angle": int(getattr(page, "rotation_angle", 0) or 0),
                        "crop_box": (
                            list(page.crop_box) if getattr(page, "crop_box", None) else None
                        ),
                        "scale": float(getattr(page, "scale", 1.0) or 1.0),
                    },
                    "tokens": [
                        {"ocr_review_token_id": t.id, "text": t.text, "bbox": list(t.bbox), "confidence": t.confidence}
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
        _stitch_split_date_entities(record)
        ser_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        role_ms = 0.0
        role_suppressed: set[str] = set()
        if self.role is not None:
            r0 = time.perf_counter()
            role_suppressed, _ = self.role.filter_non_applicants(record)
            role_ms = (time.perf_counter() - r0) * 1000
        grids = {f"page_{p.page_number}": ruled_tables(p) for p in ocr.kie_pages}
        resolution = resolve_identities(record, grids)
        if role_suppressed:
            resolution.suppressed.update(role_suppressed)
        people = resolution.people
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
        identity_started = time.perf_counter()
        identity_relations = discover_identity_records(
            record, resolution, self.re, self.settings.cpu_kie_max_relation_candidates
        )
        identity_re_ms = (time.perf_counter() - identity_started) * 1000
        people = resolution.people
        if not people:
            from app.services.kie_output import is_usable_passport_mrz

            valid_mrz = [
                p for p in (getattr(ocr, "passport_results", None) or [])
                if is_usable_passport_mrz(p)
            ]
            if len(valid_mrz) == 1:
                people = [
                    {
                        "subject_id": "mrz_person_1",
                        "kind": "APPLICANT",
                        "anchor_entity_ids": [],
                        "identity_status": "MRZ_SINGLE_PASSPORT",
                    }
                ]
        if len(people) > self.settings.cpu_kie_max_person_candidates:
            raise ProductionExtractionError("Too many semantic identity proposals.")
        record["annotation"]["subjects"] = [case, *people]
        person_ms = max(0.0, (time.perf_counter() - start) * 1000 - identity_re_ms)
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
                    eid = entity["entity_id"]
                    if eid in resolution.suppressed:
                        continue
                    if subject["kind"] == "APPLICANT":
                        owners = resolution.owners.get(eid)
                        if owners and subject["subject_id"] not in owners:
                            continue
                        if label == "FULL_NAME" and not owners:
                            continue
                        if label == "PASSPORT_NUMBER" and not owners:
                            existing_passports = [
                                e
                                for e in record["annotation"]["entities"]
                                if e["entity_id"] in subject["anchor_entity_ids"]
                                and e["labels"] == ["PASSPORT_NUMBER"]
                            ]
                            if existing_passports:
                                continue
                    rel = {
                        "subject_id": subject["subject_id"],
                        "entity_id": entity["entity_id"],
                        "field_key": field,
                    }
                    if (
                        len(relations) + len(identity_relations)
                        >= self.settings.cpu_kie_max_relation_candidates
                    ):
                        raise ProductionExtractionError(
                            "Too many RE candidates; no relations were silently discarded."
                        )
                    feat = relation_features(record, rel)
                    features.append(feat)
                    relations.append(rel)
        direct_case_fields = {
            "note.sender_organization",
            "note.recipient_organization",
            "note.issue_place",
            "note.reference_number",
        }
        shared_applicant_fields = {
            "applicant.visa_type",
            "applicant.number_of_entries",
            "applicant.proposed_place_of_visa_collection",
            "applicant.entry_date",
            "applicant.exit_date",
            "applicant.port_of_entry",
        }
        subjects = {s["subject_id"]: s for s in record["annotation"]["subjects"]}
        model_indices = []
        model_rels = []
        model_feats = []
        for idx, (rel, feat) in enumerate(zip(relations, features, strict=True)):
            subj = subjects[rel["subject_id"]]
            is_anchor = rel["entity_id"] in subj["anchor_entity_ids"]
            if is_anchor:
                rel.update(
                    score=1.0,
                    decision="LINK",
                    evidence=(
                        "MODEL_IDENTITY_PAIR"
                        if subj.get("identity_status") == "MODEL_SUPPORTED"
                        else "SOURCE_IDENTITY_RECORD"
                    ),
                )
            elif rel["field_key"] in direct_case_fields:
                rel.update(score=1.0, decision="LINK", evidence="DIRECT_CASE_FIELD")
            elif (
                subj.get("identity_status") == "MRZ_SINGLE_PASSPORT"
                and rel["field_key"] in shared_applicant_fields
            ):
                rel.update(score=1.0, decision="LINK", evidence="SINGLE_MRZ_APPLICANT_FALLBACK")
            elif (
                subj["kind"] == "APPLICANT"
                and len(people) >= 2
                and abs(feat.get("page_delta", 0.0)) >= 2.0
                and rel["field_key"] not in shared_applicant_fields
            ):
                rel.update(score=0.0, decision="NO_LINK", evidence="DISTANT_PAGE_PRUNED")
            else:
                model_indices.append(idx)
                model_rels.append(rel)
                model_feats.append(feat)
        scores = self.re.predict(record, model_rels, model_feats)
        for idx, score in zip(model_indices, scores, strict=True):
            rel = relations[idx]
            rel.update(
                score=score,
                decision="LINK" if score >= self.re.threshold else "NO_LINK",
                evidence="RE_MODEL",
            )
        constrain_relations(relations, resolution)
        re_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        prefer_dmy = self.settings.cpu_date_prefer_dmy
        output, report, warnings = build_output(record, relations, mapper, prefer_dmy=prefer_dmy)
        if resolution.unresolved:
            warnings.append(
                f"UNRESOLVED_IDENTITY_OR_OWNERSHIP: {len(resolution.unresolved)} "
                "source mentions/links retained in debug."
            )
        if not people and any(
            e["labels"] == ["FULL_NAME"] for e in record["annotation"]["entities"]
        ):
            warnings.append(
                "NO_SUPPORTED_PERSON_RECORD: name mentions were not promoted to applicants "
                "without identity evidence."
            )
        grounded = build_grounded_output(
            record,
            relations,
            mapper,
            prefer_dmy=prefer_dmy,
            engine="ser_re",
            warnings=warnings,
            pad_x=self.settings.cpu_grounded_bbox_pad_x,
            pad_y=self.settings.cpu_grounded_bbox_pad_y,
        )
        mapping_ms = (time.perf_counter() - start) * 1000
        return KieResult(
            output,
            report,
            warnings,
            {
                "ser_ms": ser_ms,
                "role_ms": role_ms,
                "person_candidates_ms": person_ms,
                "re_ms": re_ms,
                "identity_re_ms": identity_re_ms,
                "mapping_ms": mapping_ms,
            },
            {
                "runtime": "cpu",
                "ser_engine": self.ser_engine,
                "ser_threads": self.ser_threads,
                "re_threads": self.re_threads,
                "role_threads": self.role_threads,
                "re_model_pairs": len(model_rels),
                "checkpoint_quality": "REQUIRES_END_TO_END_REVIEW",
                "re_architecture": self.re.architecture,
                "ser_model": str(self.model_dir),
                "re_model": str(self.re_dir),
                "role_suppressed_count": len(role_suppressed),
                "word_count": word_count,
                "entities": record["annotation"]["entities"],
                "person_candidates": people,
                "source_records": resolution.records,
                "unresolved": resolution.unresolved,
                "suppressed_identity_mentions": sorted(resolution.suppressed),
                "relations": relations,
                "identity_relations": identity_relations,
                "relation_threshold": self.config["threshold"],
                "request_type_supported": False,
            },
            grounded=grounded,
        )
