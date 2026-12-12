"""Local-only CPU single-pass Joint LayoutLMv3 SER + Role + 2D Biaffine Pointer runtime."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from app.services.cpu_kie import KieResult, _stitch_split_date_entities
from app.services.exceptions import ProductionExtractionError
from app.services.kie_output import (
    FIELD_LABELS,
    build_grounded_output,
    build_output,
    normalize_full_name,
)

_NOTE_ONLY_LABELS = frozenset(
    {
        "NOTE_NUMBER",
        "REFERENCE_NUMBER",
        "NOTE_ISSUE_DATE",
        "NOTE_ISSUE_PLACE",
        "SENDER_ORGANIZATION",
        "RECIPIENT_ORGANIZATION",
    }
)
_LABEL_TO_NOTE_FIELD = {
    label: field for field, label in FIELD_LABELS.items() if field.startswith("note.")
}
_LABEL_TO_APP_FIELDS: dict[str, list[str]] = defaultdict(list)
for _f, _l in FIELD_LABELS.items():
    if _f.startswith("applicant."):
        _LABEL_TO_APP_FIELDS[_l].append(_f)

_HONORIFIC_RE = re.compile(
    r"^(MR|MRS|MS|MISS|DR|PROF|ENG|HE|H\.E|SIR|MADAM|LADY|HON|COL|GEN|CAPT|MAJ|LT|SGT|REV|"
    r"MME|MLLE|MONSIEUR|MADAME|ÔNG|BÀ|ANH|CHỊ)\.?\s+",
    re.IGNORECASE,
)

# Shared deterministic sub-token splitter (must stay identical to kie_pointer_v2 training)
_RE_DATE_RANGE = re.compile(r"^(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})(-)(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})(.*)$")
_RE_YEAR_DOT_WORD = re.compile(r"^(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\.)([A-Za-zÀ-ỹ].*)$")
_RE_PREFIX_DOT = re.compile(r"^((?:Mr|Mrs|Ms|Miss|Dr|Prof|No|Sr|Jr)\.)([A-Za-zÀ-ỹ0-9].*)$", re.IGNORECASE)
_RE_REL_HYPHEN = re.compile(r"^((?:Husband|Wife|Daughter|Son|Spouse|Child|Mother|Father))(-)(.+)$", re.IGNORECASE)
_RE_SUFFIX_HYPHEN = re.compile(r"^([A-Za-z0-9/]+(?:-\d+)?)(-)(Visum\w*|dated\b.*)$", re.IGNORECASE)


def _split_subtokens(chunk: str, base_offset: int) -> list[tuple[str, int, int]]:
    m = _RE_DATE_RANGE.match(chunk)
    if m:
        p1, sep, p2, tail = m.group(1), m.group(2), m.group(3), m.group(4)
        o1 = base_offset
        o2 = o1 + len(p1)
        o3 = o2 + len(sep)
        return [(p1, o1, o2), (sep, o2, o3), (p2 + tail, o3, base_offset + len(chunk))]
    m = _RE_YEAR_DOT_WORD.match(chunk)
    if m:
        p1, p2 = m.group(1), m.group(2)
        return [(p1, base_offset, base_offset + len(p1))] + _split_subtokens(p2, base_offset + len(p1))
    m = _RE_PREFIX_DOT.match(chunk)
    if m:
        p1, p2 = m.group(1), m.group(2)
        return [(p1, base_offset, base_offset + len(p1))] + _split_subtokens(p2, base_offset + len(p1))
    m = _RE_REL_HYPHEN.match(chunk)
    if m:
        p1, sep, p2 = m.group(1), m.group(2), m.group(3)
        o1 = base_offset
        o2 = o1 + len(p1)
        o3 = o2 + len(sep)
        return [(p1, o1, o2), (sep, o2, o3)] + _split_subtokens(p2, o3)
    m = _RE_SUFFIX_HYPHEN.match(chunk)
    if m:
        p1, sep, p2 = m.group(1), m.group(2), m.group(3)
        o1 = base_offset
        o2 = o1 + len(p1)
        o3 = o2 + len(sep)
        return [(p1, o1, o2), (sep, o2, o3)] + _split_subtokens(p2, o3)
    return [(chunk, base_offset, base_offset + len(chunk))]


_SAME_CELL_MERGEABLE_LABELS = frozenset(
    {
        "FULL_NAME",
        "JOB_TITLE",
        "OCCUPATION",
        "ORGANIZATION",
        "PROPOSED_PLACE_OF_VISA_COLLECTION",
        "VISA_COLLECTION_PLACE",
        "PORT_OF_ENTRY",
        "DATE_OF_BIRTH",
        "PASSPORT_ISSUE_DATE",
        "PASSPORT_EXPIRATION",
        "PASSPORT_EXPIRATION_DATE",
        "ENTRY_DATE",
        "EXIT_DATE",
    }
)


def _detect_table_word_cells(
    image_base64: str | None, boxes: list[list[int]]
) -> list[tuple[int, int] | None]:
    """Detect bordered table grid via OpenCV (~45ms) and map each word 0..1000 box to its (row, col) cell."""
    n = len(boxes)
    if not n or not image_base64:
        return [None] * n
    try:
        import cv2
        import numpy as np

        raw = base64.b64decode(image_base64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [None] * n
        h, w = img.shape[:2]
        scale = min(1.0, 1200.0 / max(1, h, w))
        small = (
            cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else img
        )
        sh, sw = small.shape[:2]
        bw = cv2.adaptiveThreshold(~small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
        h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, sw // 6), 1)))
        v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, sh // 16))))
        joints = cv2.bitwise_and(
            cv2.dilate(h_mask, np.ones((3, 3), np.uint8)),
            cv2.dilate(v_mask, np.ones((3, 3), np.uint8)),
        )
        n_labels, _, _, centroids = cv2.connectedComponentsWithStats(joints)
        pts = [(float(centroids[i][0]), float(centroids[i][1])) for i in range(1, n_labels)]
        if len(pts) < 9:
            return [None] * n

        def _cluster(vals: list[float], tol: float = 8.0) -> list[float]:
            vals_s = sorted(vals)
            groups: list[list[float]] = []
            for v in vals_s:
                if not groups or v - groups[-1][-1] > tol:
                    groups.append([v])
                else:
                    groups[-1].append(v)
            return [sum(g) / len(g) for g in groups if len(g) >= 2]

        ys = _cluster([p[1] for p in pts])
        xs = _cluster([p[0] for p in pts])
        if len(ys) < 3 or len(xs) < 3:
            return [None] * n
        if (xs[-1] - xs[0]) / max(1, sw) < 0.35 or (ys[-1] - ys[0]) / max(1, sh) < 0.05:
            return [None] * n

        ys_1000 = [y * 1000.0 / sh for y in ys]
        xs_1000 = [x * 1000.0 / sw for x in xs]
        nr, nc = len(ys_1000) - 1, len(xs_1000) - 1
        out: list[tuple[int, int] | None] = [None] * n
        for i, bx in enumerate(boxes):
            cx = 0.5 * (bx[0] + bx[2])
            cy = 0.5 * (bx[1] + bx[3])
            if cx < xs_1000[0] - 4 or cx > xs_1000[-1] + 4 or cy < ys_1000[0] - 4 or cy > ys_1000[-1] + 4:
                continue
            ri = next((r for r in range(nr) if ys_1000[r] - 3 <= cy <= ys_1000[r + 1] + 3), -1)
            ci = next((c for c in range(nc) if xs_1000[c] - 3 <= cx <= xs_1000[c + 1] + 3), -1)
            if ri >= 0 and ci >= 0:
                out[i] = (ri, ci)
        return out
    except Exception:
        return [None] * n


def _norm_box_1000(box: list[int]) -> list[float]:
    x0, y0, x1, y1 = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box]
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    return [x0, y0, x1, y1, w, h, 0.5 * (x0 + x1), 0.5 * (y0 + y1)]


def _union_box(boxes: list[list[int]]) -> list[int]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _alnum_compact(text: str) -> str:
    return "".join(ch for ch in (text or "").upper() if ch.isalnum())


def _clean_person_name(text: str) -> str:
    name = normalize_full_name(text) or ""
    while True:
        stripped = _HONORIFIC_RE.sub("", name).strip(" ,.;:-()")
        if stripped == name:
            break
        name = stripped
    tokens = name.split()
    dedup: list[str] = []
    for tok in tokens:
        if not dedup or tok != dedup[-1]:
            dedup.append(tok)
    return " ".join(dedup)


def _names_compatible(n1: str, n2: str) -> bool:
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    c1, c2 = _alnum_compact(n1), _alnum_compact(n2)
    if not c1 or not c2:
        return False
    if c1 == c2:
        return True
    if min(len(c1), len(c2)) >= 7 and SequenceMatcher(None, c1, c2).ratio() >= 0.87:
        return True
    t1 = [t for t in n1.split() if len(t) >= 2]
    t2 = [t for t in n2.split() if len(t) >= 2]
    if not t1 or not t2:
        return False
    s1, s2 = set(t1), set(t2)
    if s1 == s2:
        return True
    if len(s1 & s2) >= 2 and (s1.issubset(s2) or s2.issubset(s1)):
        return True
    if len(s1) == 1 and len(t1[0]) >= 4 and (
        t1[0] in s2 or any(SequenceMatcher(None, t1[0], x).ratio() >= 0.88 for x in s2)
    ):
        return True
    if len(s2) == 1 and len(t2[0]) >= 4 and (
        t2[0] in s1 or any(SequenceMatcher(None, t2[0], x).ratio() >= 0.88 for x in s1)
    ):
        return True
    return False


def _build_pointer_model_class():
    import torch
    import torch.nn as nn

    def _pairwise_geo(
        attr_boxes: list[list[int]],
        person_boxes: list[list[int]],
        attr_starts: list[int],
        person_starts: list[int],
        num_words: int,
        role_probs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        A, P = len(attr_boxes), len(person_boxes)
        if A == 0 or P == 0:
            return torch.zeros((A, P, 12), dtype=torch.float32, device=device)
        ab = torch.tensor([_norm_box_1000(b) for b in attr_boxes], dtype=torch.float32, device=device)
        pb = torch.tensor([_norm_box_1000(b) for b in person_boxes], dtype=torch.float32, device=device)
        ax0, ay0, ax1, ay1, aw, ah, acx, acy = [ab[:, i].unsqueeze(1) for i in range(8)]
        px0, py0, px1, py1, pw, ph, pcx, pcy = [pb[:, i].unsqueeze(0) for i in range(8)]
        dx, dy = acx - pcx, acy - pcy
        adx, ady = dx.abs(), dy.abs()
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
        y_inter = (torch.minimum(ay1, py1) - torch.maximum(ay0, py0)).clamp(min=0.0)
        same_row_iou = (y_inter / torch.minimum(ah, ph).clamp(min=1e-4)).clamp(max=1.0)
        x_inter = (torch.minimum(ax1, px1) - torch.maximum(ax0, px0)).clamp(min=0.0)
        same_col_iou = (x_inter / torch.minimum(aw, pw).clamp(min=1e-4)).clamp(max=1.0)
        a_below_p = (acy > pcy).float()
        a_right_of_p = (acx > pcx).float()
        denom = float(max(num_words, 1))
        a_st = torch.tensor(attr_starts, dtype=torch.float32, device=device).unsqueeze(1)
        p_st = torch.tensor(person_starts, dtype=torch.float32, device=device).unsqueeze(0)
        wdist = (a_st - p_st) / denom
        awdist = wdist.abs()
        rprob = role_probs.detach().unsqueeze(0).expand(A, P)
        return torch.stack(
            [dx, dy, adx, ady, same_row_iou, same_col_iou, dist, a_below_p, a_right_of_p, wdist, awdist, rprob],
            dim=-1,
        )

    class _JointPointerNet(nn.Module):
        def __init__(
            self,
            backbone,
            ser_classifier,
            num_entity_types: int,
            span_dim: int = 384,
            proj_dim: int = 256,
            hidden_size: int | None = None,
        ):
            super().__init__()
            self.backbone = backbone
            self.ser_dropout = nn.Dropout(0.1)
            self.ser_classifier = ser_classifier
            resolved_hidden = (
                int(hidden_size)
                if hidden_size is not None
                else int(backbone.config.hidden_size)
            )
            self.type_emb = nn.Embedding(num_entity_types, 64)
            self.box_mlp = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64))
            self.span_proj = nn.Sequential(
                nn.Linear(resolved_hidden + 64 + 64, span_dim),
                nn.LayerNorm(span_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            self.role_head = nn.Sequential(
                nn.Linear(span_dim, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
            )
            self.attr_q = nn.Linear(span_dim, proj_dim)
            self.person_k = nn.Linear(span_dim, proj_dim)
            self.scale = 1.0 / math.sqrt(proj_dim)
            self.geo_mlp = nn.Sequential(
                nn.Linear(12, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1)
            )
            self.shared_k = nn.Parameter(torch.zeros(proj_dim))
            self.none_k = nn.Parameter(torch.zeros(proj_dim))
            self.shared_bias_mlp = nn.Sequential(
                nn.Linear(span_dim + 3, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
            )
            self.none_bias_mlp = nn.Sequential(
                nn.Linear(span_dim + 3, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
            )

        def pool_word_hidden(self, seq_out, word_ids_list, num_words: int):
            hidden_size = seq_out.size(-1)
            device = seq_out.device
            word_sum = torch.zeros((num_words, hidden_size), dtype=seq_out.dtype, device=device)
            word_cnt = torch.zeros((num_words, 1), dtype=seq_out.dtype, device=device)
            for w_idx, wids in enumerate(word_ids_list):
                prev_wid = None
                tok_pos, tgt_wids = [], []
                for t_idx, wid in enumerate(wids):
                    if wid is None:
                        prev_wid = None
                        continue
                    if wid != prev_wid and 0 <= wid < num_words:
                        tok_pos.append(t_idx)
                        tgt_wids.append(wid)
                    prev_wid = wid
                if tok_pos:
                    pos_t = torch.tensor(tok_pos, dtype=torch.long, device=device)
                    wid_t = torch.tensor(tgt_wids, dtype=torch.long, device=device)
                    word_sum.index_add_(0, wid_t, seq_out[w_idx].index_select(0, pos_t))
                    word_cnt.index_add_(0, wid_t, torch.ones((len(tgt_wids), 1), dtype=seq_out.dtype, device=device))
            return word_sum / word_cnt.clamp(min=1.0)

        def encode_page_windows(self, input_ids, attention_mask, bbox, pixel_values, word_ids_list, num_words: int):
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                bbox=bbox,
                pixel_values=pixel_values,
            )
            seq_len = input_ids.size(1)
            seq_out = outputs.last_hidden_state[:, :seq_len, :]
            ser_logits = self.ser_classifier(self.ser_dropout(seq_out))
            return ser_logits, self.pool_word_hidden(seq_out, word_ids_list, num_words)

        def _encode_spans(self, word_hidden, spans: list[dict[str, Any]], type_to_id: dict[str, int]):
            device = word_hidden.device
            if not spans:
                return torch.zeros((0, self.span_proj[0].out_features), dtype=word_hidden.dtype, device=device)
            num_words = word_hidden.size(0)
            pooled, type_ids, box_feats = [], [], []
            for sp in spans:
                widxs = [i for i in sp["word_indices"] if 0 <= i < num_words]
                if not widxs:
                    pooled.append(torch.zeros((word_hidden.size(-1),), dtype=word_hidden.dtype, device=device))
                else:
                    pooled.append(word_hidden.index_select(0, torch.tensor(widxs, dtype=torch.long, device=device)).mean(dim=0))
                type_ids.append(type_to_id.get(sp["entity_type"], 0))
                box_feats.append(_norm_box_1000(sp["bbox"]))
            h_span = torch.stack(pooled, dim=0)
            t_emb = self.type_emb(torch.tensor(type_ids, dtype=torch.long, device=device))
            b_emb = self.box_mlp(torch.tensor(box_feats, dtype=torch.float32, device=device))
            return self.span_proj(torch.cat([h_span, t_emb, b_emb], dim=-1))

        def score_page_relations(self, word_hidden, person_mentions, attr_mentions, type_to_id, num_words: int):
            device = word_hidden.device
            P, A = len(person_mentions), len(attr_mentions)
            z_p = self._encode_spans(word_hidden, [{**pm, "entity_type": "FULL_NAME"} for pm in person_mentions], type_to_id)
            z_a = self._encode_spans(word_hidden, attr_mentions, type_to_id)
            role_logits = self.role_head(z_p).squeeze(-1) if P > 0 else torch.zeros((0,), dtype=torch.float32, device=device)
            role_probs = torch.sigmoid(role_logits) if P > 0 else torch.zeros((0,), dtype=torch.float32, device=device)
            if A == 0:
                return role_logits, torch.zeros((0, P + 2), dtype=torch.float32, device=device)
            q_a = self.attr_q(z_a)
            page_ctx = torch.tensor(
                [min(P / 10.0, 2.0), 1.0 if P >= 2 else 0.0, 1.0 if P == 0 else 0.0],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0).expand(A, 3)
            za_ctx = torch.cat([z_a, page_ctx], dim=-1)
            s_shared = (q_a @ self.shared_k) * self.scale + self.shared_bias_mlp(za_ctx).squeeze(-1)
            s_none = (q_a @ self.none_k) * self.scale + self.none_bias_mlp(za_ctx).squeeze(-1)
            if P > 0:
                k_p = self.person_k(z_p)
                s_sem = (q_a @ k_p.transpose(0, 1)) * self.scale
                geo_feats = _pairwise_geo(
                    [a["bbox"] for a in attr_mentions],
                    [p["bbox"] for p in person_mentions],
                    [a["start_word"] for a in attr_mentions],
                    [p["start_word"] for p in person_mentions],
                    num_words,
                    role_probs,
                    device,
                )
                s_geo = self.geo_mlp(geo_feats).squeeze(-1)
                ptr_logits = torch.cat([s_sem + s_geo, s_shared.unsqueeze(1), s_none.unsqueeze(1)], dim=1)
            else:
                ptr_logits = torch.stack([s_shared, s_none], dim=1)
            return role_logits, ptr_logits

    return _JointPointerNet


class CpuPointerKieRuntime:
    """Single-pass CPU Joint LayoutLMv3 SER + Role + 2D Biaffine Pointer runtime."""

    def __init__(self, settings) -> None:
        import torch
        from transformers import AutoProcessor, LayoutLMv3Model
        from transformers.models.layoutlmv3.modeling_layoutlmv3 import LayoutLMv3ClassificationHead

        self.settings = settings
        self.model_dir: Path = settings.resolve_project_path(settings.cpu_pointer_model_dir)
        backbone_dir = self.model_dir / "backbone"
        heads_path = self.model_dir / "heads.pt"
        cfg_path = self.model_dir / "pointer_config.json"
        if not (backbone_dir.is_dir() and heads_path.is_file() and cfg_path.is_file()):
            raise ProductionExtractionError(
                f"Missing ser_pointer model artifacts in {self.model_dir} "
                "(expected backbone/, heads.pt, pointer_config.json)."
            )

        self.threads = int(settings.cpu_pointer_threads or settings.cpu_kie_threads or 4)
        self.role_threshold = float(settings.cpu_pointer_role_threshold)
        torch.set_num_threads(self.threads)

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.bio_labels: list[str] = cfg["bio_labels"]
        self.entity_types: list[str] = cfg["entity_types"]
        self.id_to_label = {i: lab for i, lab in enumerate(self.bio_labels)}
        self.type_to_id = {t: i for i, t in enumerate(self.entity_types)}

        self.processor = AutoProcessor.from_pretrained(str(backbone_dir), apply_ocr=False, local_files_only=True)
        self._ov_req = None
        use_ov = getattr(settings, "cpu_pointer_engine", "pytorch") == "openvino"
        ov_xml: Path | None = None
        if use_ov:
            custom_xml = getattr(settings, "cpu_pointer_openvino_xml", None)
            ov_xml = (
                settings.resolve_project_path(custom_xml)
                if custom_xml is not None
                else (self.model_dir / "openvino_fp32" / "backbone_ser.xml")
            )
            if not ov_xml.is_file():
                use_ov = False

        net_cls = _build_pointer_model_class()
        heads = torch.load(str(heads_path), map_location="cpu")

        if use_ov and ov_xml is not None:
            import openvino as ov
            from transformers import AutoConfig

            bb_cfg = AutoConfig.from_pretrained(str(backbone_dir), local_files_only=True)
            core = ov.Core()
            compiled = core.compile_model(
                str(ov_xml),
                "CPU",
                {
                    "INFERENCE_PRECISION_HINT": "f32",
                    "INFERENCE_NUM_THREADS": int(self.threads),
                    "NUM_STREAMS": "1",
                    "PERFORMANCE_HINT": "LATENCY",
                },
            )
            self._ov_req = compiled.create_infer_request()
            self.model = net_cls(
                backbone=None,
                ser_classifier=None,
                num_entity_types=len(self.entity_types),
                span_dim=int(cfg.get("span_dim", 384)),
                proj_dim=int(cfg.get("proj_dim", 256)),
                hidden_size=int(bb_cfg.hidden_size),
            )
            head_keys = (
                "type_emb",
                "box_mlp",
                "span_proj",
                "role_head",
                "attr_q",
                "person_k",
                "geo_mlp",
                "shared_bias_mlp",
                "none_bias_mlp",
            )
            self.ser_engine = "openvino_pointer"
        else:
            backbone = LayoutLMv3Model.from_pretrained(str(backbone_dir), local_files_only=True)
            backbone.config.num_labels = len(self.bio_labels)
            ser_cls = LayoutLMv3ClassificationHead(backbone.config, pool_feature=False)
            self.model = net_cls(
                backbone=backbone,
                ser_classifier=ser_cls,
                num_entity_types=len(self.entity_types),
                span_dim=int(cfg.get("span_dim", 384)),
                proj_dim=int(cfg.get("proj_dim", 256)),
            )
            head_keys = (
                "ser_classifier",
                "type_emb",
                "box_mlp",
                "span_proj",
                "role_head",
                "attr_q",
                "person_k",
                "geo_mlp",
                "shared_bias_mlp",
                "none_bias_mlp",
            )
            self.ser_engine = "pytorch_pointer"

        for key in head_keys:
            getattr(self.model, key).load_state_dict(heads[key])
        self.model.shared_k.data.copy_(heads["shared_k"])
        self.model.none_k.data.copy_(heads["none_k"])
        self.model.eval()

    def _encode_windows(self, input_ids, attention_mask, bbox, pixel_values, word_ids_list, num_words: int):
        import numpy as np
        import torch

        if self._ov_req is not None:
            self._ov_req.infer(
                {
                    0: input_ids.numpy().astype(np.int64, copy=False),
                    1: attention_mask.numpy().astype(np.int64, copy=False),
                    2: bbox.numpy().astype(np.int64, copy=False),
                    3: pixel_values.numpy().astype(np.float32, copy=False),
                }
            )
            ser_logits = torch.from_numpy(self._ov_req.get_output_tensor(0).data.copy())
            seq_out = torch.from_numpy(self._ov_req.get_output_tensor(1).data.copy())
            word_hidden = self.model.pool_word_hidden(seq_out, word_ids_list, num_words)
            return ser_logits, word_hidden
        return self.model.encode_page_windows(
            input_ids, attention_mask, bbox, pixel_values, word_ids_list, num_words
        )

    def warmup(self) -> None:
        import numpy as np
        import torch
        from PIL import Image

        img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        enc = self.processor(
            img,
            ["NOTE", "VISA"],
            boxes=[[10, 10, 100, 30], [110, 10, 200, 30]],
            truncation=True,
            max_length=64,
            padding="max_length",
            return_tensors="pt",
        )
        pv = enc["pixel_values"]
        if isinstance(pv, list):
            pv = torch.stack([torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in pv], dim=0)
        with torch.no_grad():
            self._encode_windows(
                enc["input_ids"], enc["attention_mask"], enc["bbox"], pv, [enc.word_ids(batch_index=0)], 2
            )

    def _predict_page(self, page):
        import numpy as np
        import torch
        from PIL import Image

        words: list[str] = []
        boxes: list[list[int]] = []
        refs: list[tuple[str, int, int]] = []
        w_img, h_img = max(1, page.width), max(1, page.height)
        for token in sorted(page.tokens, key=lambda t: t.order):
            x0, y0, x1, y1 = token.bbox
            lx0 = max(0.0, min(1000.0, x0 * 1000.0 / w_img))
            ly0 = max(0.0, min(1000.0, y0 * 1000.0 / h_img))
            lx1 = max(0.0, min(1000.0, x1 * 1000.0 / w_img))
            ly1 = max(0.0, min(1000.0, y1 * 1000.0 / h_img))
            if lx1 <= lx0:
                lx1 = min(1000.0, lx0 + 1.0)
            if ly1 <= ly0:
                ly1 = min(1000.0, ly0 + 1.0)
            wy0 = max(0, min(999, int(round(ly0))))
            wy1 = max(wy0 + 1, min(1000, int(round(ly1))))
            text_len = max(1, len(token.text))
            for m in re.finditer(r"\S+", token.text):
                for tok, cs, ce in _split_subtokens(m.group(0), m.start()):
                    if not tok:
                        continue
                    wx0 = max(0, min(999, int(round(lx0 + (lx1 - lx0) * (cs / text_len)))))
                    wx1 = max(wx0 + 1, min(1000, int(round(lx0 + (lx1 - lx0) * (ce / text_len)))))
                    words.append(tok)
                    boxes.append([wx0, wy0, wx1, wy1])
                    refs.append((token.id, cs, ce))

        if not words:
            return words, boxes, refs, [], [], None

        image = Image.open(io.BytesIO(base64.b64decode(page.image_base64))).convert("RGB")
        enc = self.processor(
            image,
            words,
            boxes=boxes,
            truncation=True,
            max_length=512,
            stride=128,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        pv = enc["pixel_values"]
        if isinstance(pv, list):
            pv = torch.stack([torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in pv], dim=0)
        num_chunks = enc["input_ids"].size(0)
        wids_list = [enc.word_ids(batch_index=c) for c in range(num_chunks)]

        with torch.no_grad():
            ser_logits, word_hidden = self._encode_windows(
                enc["input_ids"], enc["attention_mask"], enc["bbox"], pv, wids_list, len(words)
            )
            probs = torch.softmax(ser_logits, dim=-1)
            conf_t, pred_t = probs.max(dim=-1)
            conf_list = conf_t.tolist()
            pred_list = pred_t.tolist()

        by_word: dict[int, tuple[str, float]] = {}
        for chunk in range(num_chunks):
            prev = None
            for pos, wid in enumerate(wids_list[chunk]):
                if wid is None or wid == prev:
                    prev = wid
                    continue
                prev = wid
                if wid not in by_word or conf_list[chunk][pos] > by_word[wid][1]:
                    by_word[wid] = (self.id_to_label[pred_list[chunk][pos]], conf_list[chunk][pos])

        min_conf = float(self.settings.cpu_kie_entity_min_confidence)
        labels = [
            by_word[i][0] if (i in by_word and by_word[i][1] >= min_conf) else "O"
            for i in range(len(words))
        ]
        confs = [by_word[i][1] if i in by_word else 0.0 for i in range(len(words))]
        return words, boxes, refs, labels, confs, word_hidden

    def extract(self, ocr, request_id: str, mapper) -> KieResult:
        import torch

        if not ocr.kie_pages and ocr.reconstructed_text.strip():
            raise ProductionExtractionError(
                "OCR did not return KIE inputs. Update/restart the private OCR service."
            )
        if len({p.page_number for p in ocr.kie_pages}) != len(ocr.kie_pages):
            raise ProductionExtractionError("Duplicate KIE page numbers.")

        t_ser_total = 0.0
        t_ptr_total = 0.0
        text = ""
        source_pages: list[dict[str, Any]] = []
        entities: list[dict[str, Any]] = []
        word_count = 0

        # Per-page intermediate state for clustering
        raw_person_records: list[dict[str, Any]] = []
        shared_attr_entities: list[tuple[dict[str, Any], float]] = []
        note_entities: list[dict[str, Any]] = []
        blocked_group_codes: set[str] = set()

        for sequence, page in enumerate(ocr.kie_pages, 1):
            text += f"[PAGE {page.page_number}]\n[TYPE: {page.page_type}]\n[ROLE: NOTE]\n[TEXT]\n"
            offsets: dict[str, int] = {}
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
                        "crop_box": list(page.crop_box) if getattr(page, "crop_box", None) else None,
                        "scale": float(getattr(page, "scale", 1.0) or 1.0),
                    },
                    "tokens": [
                        {"ocr_review_token_id": t.id, "text": t.text, "bbox": list(t.bbox), "confidence": t.confidence}
                        for t in page.tokens
                    ],
                }
            )

            t0 = time.perf_counter()
            words, boxes, refs, labels, confs, word_hidden = self._predict_page(page)
            t_ser_total += (time.perf_counter() - t0) * 1000.0
            word_count += len(words)
            if not words or word_hidden is None:
                continue

            # Detect bordered table cells (0 MB RAM, ~45ms) as hard barriers + same-cell entity stitcher
            cell_of = _detect_table_word_cells(getattr(page, "image_base64", None), boxes)

            # Decode BIO groups into entities (never cross a table cell boundary!)
            groups: list[tuple[str, list[int]]] = []
            current: list[int] = []
            kind: str | None = None
            for i, lab in enumerate(labels):
                if lab == "O" or not re.fullmatch(r"[BI]-[A-Z][A-Z_0-9]*", lab):
                    if current and kind:
                        groups.append((kind, current))
                    current, kind = [], None
                    continue
                prefix, next_kind = lab.split("-", 1)
                crossed_cell = bool(current) and (
                    cell_of[i] != cell_of[current[-1]]
                    and (cell_of[i] is not None or cell_of[current[-1]] is not None)
                )
                if current and (prefix == "B" or next_kind != kind or crossed_cell):
                    if kind:
                        groups.append((kind, current))
                    current = []
                kind = next_kind
                current.append(i)
            if current and kind:
                groups.append((kind, current))

            # Merge fragmented same-label entities inside the same bordered table cell (e.g. 5-line job_title or 2-line date)
            if any(c is not None for c in cell_of):
                merged_groups: list[tuple[str, list[int]]] = []
                cell_group_idx: dict[tuple[str, tuple[int, int]], int] = {}
                for g_label, g_idxs in groups:
                    g_cell = cell_of[g_idxs[0]]
                    if g_cell is not None and g_label in _SAME_CELL_MERGEABLE_LABELS:
                        key = (g_label, g_cell)
                        if key in cell_group_idx:
                            prev_idxs = merged_groups[cell_group_idx[key]][1]
                            # For FULL_NAME, only merge fragments if they are directly adjacent in the cell
                            # (avoid merging two different people mentioned in one cell like "Son of Mrs. A and Mr. B")
                            if g_label == "FULL_NAME" and (min(g_idxs) - max(prev_idxs)) > 1:
                                merged_groups.append((g_label, g_idxs))
                            else:
                                prev_idxs.extend(g_idxs)
                        else:
                            cell_group_idx[key] = len(merged_groups)
                            merged_groups.append((g_label, list(g_idxs)))
                    else:
                        merged_groups.append((g_label, g_idxs))
                # Sort merged word indices inside each cell in top-to-bottom, left-to-right reading order
                for idx_m, (g_label, g_idxs) in enumerate(merged_groups):
                    if len(g_idxs) > 1 and cell_of[g_idxs[0]] is not None:
                        g_idxs_sorted = sorted(
                            dict.fromkeys(g_idxs),
                            key=lambda wi: (round(boxes[wi][1] / 12.0), boxes[wi][0], wi),
                        )
                        merged_groups[idx_m] = (g_label, g_idxs_sorted)
                groups = merged_groups

            page_persons: list[dict[str, Any]] = []
            page_attrs: list[dict[str, Any]] = []
            pp_page_counts: Counter[str] = Counter()

            for label, indices in groups:
                spans: list[tuple[str, int, int]] = []
                for i in indices:
                    tok_id, s0, s1 = refs[i]
                    if spans and spans[-1][0] == tok_id and spans[-1][2] <= s0:
                        spans[-1] = (tok_id, spans[-1][1], s1)
                    else:
                        spans.append((tok_id, s0, s1))
                eid = f"e_{len(entities) + 1}"
                ent_text = " ".join(words[i] for i in indices)
                ent_obj = {
                    "entity_id": eid,
                    "labels": [label],
                    "text_spans": [
                        {"start": offsets[t] + s0, "end": offsets[t] + s1, "text": tokens[t].text[s0:s1]}
                        for t, s0, s1 in spans
                    ],
                    "ocr_spans": [
                        {
                            "page_id": pid,
                            "ocr_review_token_id": t,
                            "start": s0,
                            "end": s1,
                            "text": tokens[t].text[s0:s1],
                        }
                        for t, s0, s1 in spans
                    ],
                    "confidence": min(confs[i] for i in indices),
                }
                entities.append(ent_obj)
                bbox = _union_box([boxes[i] for i in indices])
                meta = {
                    "entity": ent_obj,
                    "entity_id": eid,
                    "entity_type": label,
                    "word_indices": indices,
                    "start_word": indices[0],
                    "end_word": indices[-1],
                    "bbox": bbox,
                    "text": ent_text,
                }
                if label in _NOTE_ONLY_LABELS:
                    note_entities.append(ent_obj)
                elif label == "FULL_NAME":
                    page_persons.append(meta)
                elif label in _LABEL_TO_APP_FIELDS:
                    page_attrs.append(meta)
                    if label == "PASSPORT_NUMBER":
                        np_val = _alnum_compact(ent_text)
                        if np_val:
                            pp_page_counts[np_val] += 1

            # Merge vertically stacked multi-line FULL_NAME fragments inside the same table cell
            merged_persons: list[dict[str, Any]] = []
            for pm in sorted(page_persons, key=lambda x: (x["bbox"][1], x["bbox"][0])):
                if merged_persons:
                    prev = merged_persons[-1]
                    pb, cb = prev["bbox"], pm["bbox"]
                    x_ov = max(0, min(pb[2], cb[2]) - max(pb[0], cb[0]))
                    min_w = max(1, min(pb[2] - pb[0], cb[2] - cb[0]))
                    h_ref = max(12, min(pb[3] - pb[1], cb[3] - cb[1]))
                    y_gap = cb[1] - pb[3]
                    if (
                        (x_ov / min_w >= 0.55)
                        and (-5 <= y_gap <= 0.65 * h_ref)
                        and (len(prev["text"].split()) <= 2 or len(pm["text"].split()) <= 2)
                    ):
                        prev["word_indices"] = sorted(set(prev["word_indices"] + pm["word_indices"]))
                        prev["start_word"] = min(prev["start_word"], pm["start_word"])
                        prev["end_word"] = max(prev["end_word"], pm["end_word"])
                        prev["bbox"] = _union_box([pb, cb])
                        prev["text"] = prev["text"] + " " + pm["text"]
                        prev["entity"]["text_spans"].extend(pm["entity"]["text_spans"])
                        prev["entity"]["ocr_spans"].extend(pm["entity"]["ocr_spans"])
                        prev["entity"]["confidence"] = min(prev["entity"]["confidence"], pm["entity"]["confidence"])
                        continue
                merged_persons.append(pm)
            page_persons = merged_persons

            # Table Identity Guard: passport string repeated >= 3 times on same page is a group/dispatch code
            blocked_pps = {k for k, cnt in pp_page_counts.items() if cnt >= 3}
            blocked_group_codes |= blocked_pps

            t1 = time.perf_counter()
            with torch.no_grad():
                role_logits, ptr_logits = self.model.score_page_relations(
                    word_hidden, page_persons, page_attrs, self.type_to_id, len(words)
                )
                role_probs = torch.sigmoid(role_logits).tolist() if page_persons else []
                ptr_probs = torch.softmax(ptr_logits, dim=-1) if page_attrs else None
                ptr_preds = ptr_logits.argmax(dim=-1).tolist() if page_attrs else []
            t_ptr_total += (time.perf_counter() - t1) * 1000.0

            page_local_recs: dict[int, dict[str, Any]] = {}
            for p_idx, (pm, rp) in enumerate(zip(page_persons, role_probs)):
                if rp < self.role_threshold:
                    continue
                cname = _clean_person_name(pm["text"])
                if not cname or len(cname) < 2:
                    continue
                page_local_recs[p_idx] = {
                    "name": cname,
                    "role_score": float(rp),
                    "name_entities": [pm["entity"]],
                    "passports": set(),
                    "attr_links": [],  # list of (entity_dict, score)
                }

            P = len(page_persons)
            shared_slot, none_slot = P, P + 1
            for a_idx, (attr, slot) in enumerate(zip(page_attrs, ptr_preds)):
                score = float(ptr_probs[a_idx, slot].item()) if ptr_probs is not None else 1.0
                if slot == none_slot:
                    continue
                if slot == shared_slot:
                    shared_attr_entities.append((attr["entity"], score))
                elif slot in page_local_recs:
                    ent_obj = attr["entity"]
                    if attr["entity_type"] == "PASSPORT_NUMBER":
                        np_val = _alnum_compact(attr["text"])
                        if np_val in blocked_pps:
                            continue
                        if np_val:
                            page_local_recs[slot]["passports"].add(np_val)
                    page_local_recs[slot]["attr_links"].append((ent_obj, score))

            raw_person_records.extend(page_local_recs.values())

        record: dict[str, Any] = {
            "source": {"case_id": request_id},
            "input": {"text": text, "pages": source_pages},
            "annotation": {"entities": entities, "subjects": []},
        }
        _stitch_split_date_entities(record)

        # Cluster raw_person_records into unique applicants (longest names first)
        t_cluster0 = time.perf_counter()
        raw_person_records.sort(
            key=lambda r: (len(r["name"].split()), len(r["name"]), len(r["attr_links"])),
            reverse=True,
        )
        clusters: list[dict[str, Any]] = []
        for pr in raw_person_records:
            matched = None
            for cl in clusters:
                if pr["passports"] and (pr["passports"] & cl["passports"]):
                    matched = cl
                    break
            if matched is None:
                cands = [
                    cl
                    for cl in clusters
                    if any(_names_compatible(pr["name"], en) for en in cl["names"])
                    and not (pr["passports"] and cl["passports"] and not (pr["passports"] & cl["passports"]))
                ]
                if len(cands) == 1:
                    matched = cands[0]
                elif len(cands) > 1 and len(pr["name"].split()) == 1:
                    shared_attr_entities.extend(pr["attr_links"])
                    continue
                elif len(cands) > 1:
                    matched = max(
                        cands,
                        key=lambda cl: max(
                            SequenceMatcher(None, _alnum_compact(pr["name"]), _alnum_compact(en)).ratio()
                            for en in cl["names"]
                        ),
                    )
            if matched is None:
                clusters.append(
                    {
                        "names": {pr["name"]},
                        "passports": set(pr["passports"]),
                        "name_entities": list(pr["name_entities"]),
                        "attr_links": list(pr["attr_links"]),
                        "role_confidence": pr['role_score'],
                    }
                )
            else:
                matched["names"].add(pr["name"])
                matched["passports"] |= pr["passports"]
                matched["name_entities"].extend(pr["name_entities"])
                matched["attr_links"].extend(pr["attr_links"])
                matched['role_confidence'] = min(matched['role_confidence'], pr['role_score'])

        # Guard against concatenated 2-person spans
        if len(clusters) >= 3:
            kept: list[dict[str, Any]] = []
            for i, cl in enumerate(clusters):
                cname_compact = _alnum_compact(max(cl["names"], key=len))
                contained = 0
                for j, other in enumerate(clusters):
                    if i == j:
                        continue
                    oname = _alnum_compact(max(other["names"], key=len))
                    if len(oname) >= 8 and oname in cname_compact and len(cname_compact) > len(oname) * 1.4:
                        contained += 1
                if contained >= 2:
                    shared_attr_entities.extend(cl["attr_links"])
                    continue
                kept.append(cl)
            clusters = kept

        # Drop orphan 0-attribute mentions when grounded applicants already exist
        non_orphan = [cl for cl in clusters if cl["attr_links"]]
        if non_orphan:
            clusters = non_orphan

        # Single-MRZ fallback when letter yields 0 applicants but 1 valid MRZ exists
        people: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        case_subject = {
            "subject_id": request_id,
            "kind": "CASE",
            "anchor_entity_ids": [],
            "identity_status": "CONFIRMED",
        }

        for ent in note_entities:
            fk = _LABEL_TO_NOTE_FIELD.get(ent["labels"][0])
            if fk:
                relations.append(
                    {
                        "subject_id": request_id,
                        "subject_kind": "CASE",
                        "entity_id": ent["entity_id"],
                        "field_key": fk,
                        "score": float(ent.get("confidence", 1.0)),
                        "decision": "LINK",
                        "evidence": "CASE_ENTITY",
                    }
                )

        if not clusters:
            from app.services.kie_output import is_usable_passport_mrz

            valid_mrz = [
                p for p in (getattr(ocr, "passport_results", None) or []) if is_usable_passport_mrz(p)
            ]
            if len(valid_mrz) == 1:
                people.append(
                    {
                        "subject_id": "mrz_person_1",
                        "kind": "APPLICANT",
                        "anchor_entity_ids": [],
                        "identity_status": "MRZ_SINGLE_PASSPORT",
                    }
                )
        else:
            for idx, cl in enumerate(clusters, 1):
                sid = f"person_{idx}"
                # Keep best (longest) name entity first so primary full_name is canonical
                sorted_names = sorted(
                    cl["name_entities"],
                    key=lambda e: (
                        len(_clean_person_name(" ".join(s["text"] for s in e["text_spans"])).split()),
                        len(_clean_person_name(" ".join(s["text"] for s in e["text_spans"]))),
                    ),
                    reverse=True,
                )
                people.append(
                    {
                        "subject_id": sid,
                        "kind": "APPLICANT",
                        "anchor_entity_ids": [e["entity_id"] for e in sorted_names],
                        "identity_status": "CONFIRMED",
                        "role_confidence": cl['role_confidence'],
                    }
                )
                # Link canonical full_name entity (and any distinct full_name mentions)
                seen_edges: set[tuple[str, str]] = set()
                for ne in sorted_names[:1]:
                    key = (ne["entity_id"], "applicant.full_name")
                    if key not in seen_edges:
                        seen_edges.add(key)
                        relations.append(
                            {
                                "subject_id": sid,
                                "subject_kind": "APPLICANT",
                                "entity_id": ne["entity_id"],
                                "field_key": "applicant.full_name",
                                "score": float(ne.get("confidence", 1.0)),
                                "decision": "LINK",
                                "evidence": "POINTER_2D_ANCHOR",
                            }
                        )
                for ent, score in cl["attr_links"]:
                    for fk in _LABEL_TO_APP_FIELDS.get(ent["labels"][0], ()):
                        key = (ent["entity_id"], fk)
                        if key in seen_edges:
                            continue
                        seen_edges.add(key)
                        relations.append(
                            {
                                "subject_id": sid,
                                "subject_kind": "APPLICANT",
                                "entity_id": ent["entity_id"],
                                "field_key": fk,
                                "score": score,
                                "decision": "LINK",
                                "evidence": "POINTER_2D",
                            }
                        )

        # Attach SHARED_ALL entities to every applicant
        if people and shared_attr_entities:
            existing_edges = {(r["subject_id"], r["entity_id"], r["field_key"]) for r in relations}
            for ent, score in shared_attr_entities:
                for fk in _LABEL_TO_APP_FIELDS.get(ent["labels"][0], ()):
                    for person in people:
                        edge_key = (person["subject_id"], ent["entity_id"], fk)
                        if edge_key in existing_edges:
                            continue
                        existing_edges.add(edge_key)
                        relations.append(
                            {
                                "subject_id": person["subject_id"],
                                "subject_kind": "APPLICANT",
                                "entity_id": ent["entity_id"],
                                "field_key": fk,
                                "score": score,
                                "decision": "LINK",
                                "evidence": "POINTER_2D_SHARED",
                            }
                        )

        valid_entity_ids = {e["entity_id"] for e in record["annotation"]["entities"]}
        relations = [r for r in relations if r["entity_id"] in valid_entity_ids]
        for person in people:
            if "anchor_entity_ids" in person:
                person["anchor_entity_ids"] = [eid for eid in person["anchor_entity_ids"] if eid in valid_entity_ids]

        roles = {person['subject_id']: person['role_confidence'] for person in people if 'role_confidence' in person}
        for relation in relations:
            if relation['subject_id'] in roles:
                relation['role_confidence'] = roles[relation['subject_id']]
        record["annotation"]["subjects"] = [case_subject, *people]
        person_ms = (time.perf_counter() - t_cluster0) * 1000.0

        t_map0 = time.perf_counter()
        prefer_dmy = self.settings.cpu_date_prefer_dmy
        output, report, warnings = build_output(record, relations, mapper, prefer_dmy=prefer_dmy)
        grounded = build_grounded_output(
            record,
            relations,
            mapper,
            prefer_dmy=prefer_dmy,
            engine="ser_pointer",
            warnings=warnings,
            pad_x=self.settings.cpu_grounded_bbox_pad_x,
            pad_y=self.settings.cpu_grounded_bbox_pad_y,
        )
        mapping_ms = (time.perf_counter() - t_map0) * 1000.0

        return KieResult(
            output=output,
            catalog_report=report,
            warnings=warnings,
            timings={
                "ser_ms": t_ser_total,
                "role_ms": 0.0,
                "person_candidates_ms": person_ms,
                "re_ms": t_ptr_total,
                "identity_re_ms": 0.0,
                "mapping_ms": mapping_ms,
            },
            debug={
                "runtime": "cpu",
                "engine": "ser_pointer",
                "ser_engine": self.ser_engine,
                "pointer_threads": self.threads,
                "pointer_model": str(self.model_dir),
                "word_count": word_count,
                "blocked_group_codes": sorted(blocked_group_codes),
                "entities": entities,
                "person_candidates": people,
                "relations": relations,
                "request_type_supported": False,
            },
            grounded=grounded,
        )
