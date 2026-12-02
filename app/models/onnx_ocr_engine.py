"""CPU ONNX split detection/recognition OCR engine compatible with ProductionOcrService."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import Settings
from app.models.paddle_ocr_engine import (
    OcrModelUnavailableError,
    OcrTokenPrediction,
    prepare_paddlex_runtime,
)


def _extract_payload(result: Any) -> dict[str, Any]:
    data = getattr(result, "json", result)
    if callable(data):
        data = data()
    if isinstance(data, str):
        data = json.loads(data)
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected OCR result payload type.")
    nested = data.get("res")
    return nested if isinstance(nested, dict) else data


def _crop_quad(image: np.ndarray, polygon: Any) -> np.ndarray:
    import cv2

    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4:
        points = cv2.boxPoints(cv2.minAreaRect(points))
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    ordered = np.roll(ordered, -int(ordered.sum(axis=1).argmin()), axis=0)
    width = max(
        1,
        round(
            max(np.linalg.norm(ordered[0] - ordered[1]), np.linalg.norm(ordered[2] - ordered[3]))
        ),
    )
    height = max(
        1,
        round(
            max(np.linalg.norm(ordered[0] - ordered[3]), np.linalg.norm(ordered[1] - ordered[2]))
        ),
    )
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    crop = cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(ordered, target),
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(np.rot90(crop) if height / width >= 1.5 else crop)


class OnnxSplitOcrEngine:
    """Split ONNXRuntime CPU detector + recognizer matching verified benchmark settings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.effective_device = "cpu"
        prepare_paddlex_runtime(settings)
        det_dir = Settings.resolve_optional_project_path(settings.ocr_detection_model_dir)
        rec_dir = Settings.resolve_optional_project_path(settings.ocr_recognition_model_dir)
        for name, path in (("detection", det_dir), ("recognition", rec_dir)):
            if path is None or not (path / "inference.onnx").is_file() or not (path / "inference.yml").is_file():
                raise OcrModelUnavailableError(
                    f"Configured ONNX OCR {name} model directory is invalid: {path}"
                )
        try:
            from paddleocr import TextDetection, TextRecognition
        except ImportError as exc:
            raise OcrModelUnavailableError("paddleocr is required for OnnxSplitOcrEngine.") from exc

        det_threads = settings.cpu_ocr_detector_threads
        rec_threads = settings.cpu_ocr_recognizer_threads
        self._batch_size = settings.ocr_recognition_batch_size
        self._min_confidence = settings.ocr_min_confidence
        self._detector = TextDetection(
            model_name=settings.ocr_detection_model_name,
            model_dir=str(det_dir),
            limit_side_len=settings.cpu_ocr_limit_side_len,
            limit_type="max",
            device="cpu",
            engine="onnxruntime",
            enable_hpi=False,
            enable_mkldnn=False,
            cpu_threads=det_threads,
            engine_config={
                "providers": ["CPUExecutionProvider"],
                "intra_op_num_threads": det_threads,
                "inter_op_num_threads": 1,
            },
        )
        self._recognizer = TextRecognition(
            model_name=settings.ocr_recognition_model_name,
            model_dir=str(rec_dir),
            device="cpu",
            engine="onnxruntime",
            enable_hpi=False,
            enable_mkldnn=False,
            cpu_threads=rec_threads,
            engine_config={
                "providers": ["CPUExecutionProvider"],
                "intra_op_num_threads": rec_threads,
                "inter_op_num_threads": 1,
            },
        )

    @property
    def model_name(self) -> str:
        return (
            f"onnx:{self._settings.ocr_detection_model_name}+"
            f"{self._settings.ocr_recognition_model_name}"
        )

    def predict(self, image_path: Path) -> list[OcrTokenPrediction]:
        from PIL import Image

        with Image.open(image_path) as source:
            return self.predict_image(source.convert("RGB"))

    def predict_image(self, image: Any) -> list[OcrTokenPrediction]:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        height, width = bgr.shape[:2]
        det_results = list(self._detector.predict(bgr))
        if not det_results:
            return []
        raw = _extract_payload(det_results[0])
        polygons = list(raw.get("dt_polys", []))
        if not polygons:
            return []
        crops = [_crop_quad(bgr, poly) for poly in polygons]
        boxes: list[tuple[int, int, int, int]] = []
        clean_polys: list[list[list[int]]] = []
        for poly in polygons:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            x1 = max(0, int(math.floor(float(pts[:, 0].min()))))
            y1 = max(0, int(math.floor(float(pts[:, 1].min()))))
            x2 = min(width, int(math.ceil(float(pts[:, 0].max()))))
            y2 = min(height, int(math.ceil(float(pts[:, 1].max()))))
            boxes.append((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
            clean_polys.append([[int(round(float(x))), int(round(float(y)))] for x, y in pts])

        order = sorted(
            range(len(crops)), key=lambda i: crops[i].shape[1] / max(1, crops[i].shape[0])
        )
        candidates: list[tuple[str, float, tuple[int, int, int, int], list[list[int]]]] = []
        for offset in range(0, len(order), self._batch_size):
            indices = order[offset : offset + self._batch_size]
            outputs = list(
                self._recognizer.predict([crops[i] for i in indices], batch_size=self._batch_size)
            )
            for idx, res in zip(indices, outputs, strict=True):
                value = _extract_payload(res)
                text = str(value.get("rec_text") or "").strip()
                conf = float(value.get("rec_score") or 0.0)
                if text and conf >= self._min_confidence:
                    candidates.append((text, conf, boxes[idx], clean_polys[idx]))

        candidates.sort(key=lambda item: (item[2][1], item[2][0], item[2][3]))
        return [
            OcrTokenPrediction(
                token_id=f"t_{i:04d}",
                token_index=i,
                text=text,
                confidence=conf,
                bbox=bbox,
                polygon=poly,
            )
            for i, (text, conf, bbox, poly) in enumerate(candidates, start=1)
        ]

    def predict_images(self, images: list[Any]) -> list[list[OcrTokenPrediction]]:
        return [self.predict_image(img) for img in images]

    def close(self) -> None:
        self._recognizer.close()
        self._detector.close()
