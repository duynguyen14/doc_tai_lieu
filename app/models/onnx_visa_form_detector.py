"""Pure ONNX Runtime CPU detector for VISA_APPLICATION_FORM (YOLO11n 19-class)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from app.schemas.visa_form_reading import VISA_FORM_FIELD_CODES


@dataclass(frozen=True)
class VisaFormDetection:
    field_code: str
    bbox: list[int]
    confidence: float


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _iou(boxes[idx], boxes[rest])
        order = rest[ious <= iou_threshold]
    return keep


def letterbox_image(image: Image.Image, target_size: int) -> tuple[np.ndarray, float, float, float]:
    """Resize preserving aspect ratio with 114-gray padding to target_size x target_size."""
    w, h = image.size
    scale = min(target_size / max(w, 1), target_size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_x = (target_size - new_w) / 2.0
    pad_y = (target_size - new_h) / 2.0
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    canvas.paste(resized, (int(round(pad_x - 0.1)), int(round(pad_y - 0.1))))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, H, W]
    return arr, scale, pad_x, pad_y


def decode_yolo_detections(
    raw_output: np.ndarray,
    *,
    class_names: dict[int, str],
    orig_width: int,
    orig_height: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[VisaFormDetection]:
    """Decode Ultralytics ONNX [1, 4+C, N] output into best 1 box per field_code."""
    pred = raw_output
    if pred.ndim == 3:
        pred = pred[0]
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T  # [N, 4+C]
    if pred.shape[1] < 5:
        return []

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    mask = scores >= confidence_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = (cx - bw / 2.0 - pad_x) / scale
    y1 = (cy - bh / 2.0 - pad_y) / scale
    x2 = (cx + bw / 2.0 - pad_x) / scale
    y2 = (cy + bh / 2.0 - pad_y) / scale
    boxes_xyxy = np.stack(
        [
            np.clip(x1, 0.0, float(orig_width)),
            np.clip(y1, 0.0, float(orig_height)),
            np.clip(x2, 0.0, float(orig_width)),
            np.clip(y2, 0.0, float(orig_height)),
        ],
        axis=1,
    )

    best_by_code: dict[str, VisaFormDetection] = {}
    for cid in np.unique(class_ids):
        code = class_names.get(int(cid))
        if not code or code not in VISA_FORM_FIELD_CODES:
            continue
        cls_mask = class_ids == cid
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = scores[cls_mask]
        keep = _nms(cls_boxes, cls_scores, iou_threshold)
        if not keep:
            continue
        top_idx = keep[0]
        b = cls_boxes[top_idx]
        box_int = [
            max(0, math.floor(float(b[0]))),
            max(0, math.floor(float(b[1]))),
            min(orig_width, math.ceil(float(b[2]))),
            min(orig_height, math.ceil(float(b[3]))),
        ]
        if box_int[2] <= box_int[0] or box_int[3] <= box_int[1]:
            continue
        best_by_code[code] = VisaFormDetection(
            field_code=code,
            bbox=box_int,
            confidence=round(float(cls_scores[top_idx]), 4),
        )

    return [best_by_code[code] for code in VISA_FORM_FIELD_CODES if code in best_by_code]


class OnnxVisaFormDetector:
    """CPU ONNX Runtime detector for 19 visa application form fields."""

    def __init__(
        self,
        model_path: Path,
        *,
        image_size: int = 1280,
        confidence_threshold: float = 0.25,
        cpu_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.image_size = int(image_size)
        self.confidence_threshold = float(confidence_threshold)

        labels_path = self.model_path.parent / "labels.json"
        if labels_path.is_file():
            raw = json.loads(labels_path.read_text(encoding="utf-8"))
            self.class_names = {int(k): str(v) for k, v in raw.items()}
        else:
            self.class_names = {i: code for i, code in enumerate(VISA_FORM_FIELD_CODES)}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(cpu_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_image(self, image: Image.Image) -> list[VisaFormDetection]:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        tensor, scale, pad_x, pad_y = letterbox_image(rgb, self.image_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        return decode_yolo_detections(
            outputs[0],
            class_names=self.class_names,
            orig_width=rgb.width,
            orig_height=rgb.height,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            confidence_threshold=self.confidence_threshold,
        )
