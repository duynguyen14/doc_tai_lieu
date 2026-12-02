"""Batch CPU ONNX document orientation classifier matching PP-LCNet_x1_0_doc_ori."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.models.paddle_orientation import OrientationModelUnavailableError, OrientationPrediction

ORIENTATION_LABELS = (0, 90, 180, 270)


def preprocess_orientation_bgr(
    image: Image.Image, *, short_side: int = 256, crop_size: int = 224
) -> np.ndarray:
    import cv2

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr = rgb[:, :, ::-1]
    h, w = bgr.shape[:2]
    scale = short_side / float(min(h, w))
    new_w = max(crop_size, int(round(w * scale)))
    new_h = max(crop_size, int(round(h * scale)))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    y0 = (new_h - crop_size) // 2
    x0 = (new_w - crop_size) // 2
    cropped = resized[y0 : y0 + crop_size, x0 : x0 + crop_size]
    arr = cropped.astype(np.float32) * (1.0 / 255.0)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


class OnnxOrientationClassifier:
    def __init__(self, settings: Settings) -> None:
        model_path = settings.resolve_optional_project_path(
            settings.cpu_orientation_onnx_model_path
        )
        if model_path is None or not model_path.is_file():
            raise OrientationModelUnavailableError(
                f"Configured ONNX orientation model does not exist: {model_path}"
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise OrientationModelUnavailableError(
                "onnxruntime is required for ONNX orientation classification."
            ) from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, settings.cpu_orientation_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._min_confidence = settings.ocr_orientation_min_confidence
        self._model_path = model_path
        self.effective_device = "cpu"

    @property
    def model_name(self) -> str:
        return f"onnx:{self._model_path.name}"

    def predict_image(self, image: Any) -> OrientationPrediction:
        return self.predict_images([image])[0]

    def predict_images(self, images: list[Image.Image]) -> list[OrientationPrediction]:
        if not images:
            return []
        batch = np.stack([preprocess_orientation_bgr(img) for img in images], axis=0)
        raw = self._session.run(None, {self._input_name: batch})[0]
        scores = np.asarray(raw, dtype=np.float32)
        if scores.min() < 0.0 or not np.allclose(scores.sum(axis=-1), 1.0, atol=1e-2):
            shifted = scores - scores.max(axis=-1, keepdims=True)
            exps = np.exp(shifted)
            scores = exps / exps.sum(axis=-1, keepdims=True)
        predictions: list[OrientationPrediction] = []
        for row in scores:
            idx = int(np.argmax(row))
            predicted_angle = ORIENTATION_LABELS[idx]
            confidence = float(row[idx])
            applied = predicted_angle if confidence >= self._min_confidence else 0
            predictions.append(
                OrientationPrediction(
                    angle=applied,
                    confidence=confidence,
                    predicted_angle=predicted_angle,
                )
            )
        return predictions
