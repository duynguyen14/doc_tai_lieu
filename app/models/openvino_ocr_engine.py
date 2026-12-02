"""CPU OpenVINO FP32 split detection/recognition OCR engine with optional multi-page parallelism."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import yaml

from app.core.config import Settings
from app.models.onnx_ocr_engine import _crop_quad
from app.models.paddle_ocr_engine import (
    OcrModelUnavailableError,
    OcrTokenPrediction,
    prepare_paddlex_runtime,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid PaddleX inference config: {path}")
    return data


def _extract_det_specs(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    norm_cfg: dict[str, Any] = {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "scale": 1.0 / 255.0,
        "order": "hwc",
    }
    for op in (config.get("PreProcess") or {}).get("transform_ops") or []:
        if isinstance(op, dict) and "NormalizeImage" in op and isinstance(op["NormalizeImage"], dict):
            norm_cfg.update(op["NormalizeImage"])
    post_cfg = dict(config.get("PostProcess") or {})
    return norm_cfg, post_cfg


def _extract_rec_specs(config: dict[str, Any]) -> tuple[list[int], list[str]]:
    image_shape = [3, 48, 640]
    for op in (config.get("PreProcess") or {}).get("transform_ops") or []:
        if isinstance(op, dict) and "RecResizeImg" in op and isinstance(op["RecResizeImg"], dict):
            raw_shape = op["RecResizeImg"].get("image_shape")
            if isinstance(raw_shape, list) and len(raw_shape) == 3:
                image_shape = [int(v) for v in raw_shape]
    post_cfg = config.get("PostProcess") or {}
    char_dict = post_cfg.get("character_dict")
    if not isinstance(char_dict, list) or not char_dict:
        raise RuntimeError("Recognition inference.yml is missing PostProcess.character_dict")
    return image_shape, [str(ch) for ch in char_dict]


def _compile_ov_model(
    core: Any,
    model_path: Path,
    *,
    num_threads: int,
    num_streams: int,
) -> Any:
    config: dict[str, Any] = {
        "INFERENCE_PRECISION_HINT": "f32",
        "INFERENCE_NUM_THREADS": int(num_threads),
        "NUM_STREAMS": str(int(num_streams)),
        "PERFORMANCE_HINT": "THROUGHPUT" if num_streams > 1 else "LATENCY",
    }
    model = core.read_model(str(model_path))
    return core.compile_model(model, "CPU", config)


class OpenVinoSplitOcrEngine:
    """Lossless FP32 OpenVINO CPU split detector + recognizer matching PaddleX pre/post."""

    def __init__(self, settings: Settings) -> None:
        prepare_paddlex_runtime(settings)
        det_dir = Settings.resolve_optional_project_path(settings.ocr_detection_model_dir)
        rec_dir = Settings.resolve_optional_project_path(settings.ocr_recognition_model_dir)
        self._init_from_paths(
            det_dir=det_dir,
            rec_dir=rec_dir,
            det_name=settings.ocr_detection_model_name,
            rec_name=settings.ocr_recognition_model_name,
            limit_side_len=settings.cpu_ocr_limit_side_len,
            det_threads=settings.cpu_ocr_detector_threads,
            rec_threads=settings.cpu_ocr_recognizer_threads,
            batch_size=settings.ocr_recognition_batch_size,
            min_confidence=settings.ocr_min_confidence,
            page_workers=settings.cpu_ocr_page_workers,
        )

    @classmethod
    def from_paths(
        cls,
        *,
        det_dir: Path,
        rec_dir: Path,
        det_name: str,
        rec_name: str,
        limit_side_len: int = 1280,
        det_threads: int = 16,
        rec_threads: int = 4,
        batch_size: int = 8,
        min_confidence: float = 0.0,
        page_workers: int = 1,
    ) -> OpenVinoSplitOcrEngine:
        instance = cls.__new__(cls)
        instance._init_from_paths(
            det_dir=det_dir,
            rec_dir=rec_dir,
            det_name=det_name,
            rec_name=rec_name,
            limit_side_len=limit_side_len,
            det_threads=det_threads,
            rec_threads=rec_threads,
            batch_size=batch_size,
            min_confidence=min_confidence,
            page_workers=page_workers,
        )
        return instance

    def _init_from_paths(
        self,
        *,
        det_dir: Path | None,
        rec_dir: Path | None,
        det_name: str,
        rec_name: str,
        limit_side_len: int,
        det_threads: int,
        rec_threads: int,
        batch_size: int,
        min_confidence: float,
        page_workers: int,
    ) -> None:
        self.effective_device = "cpu"
        self._det_name = det_name
        self._rec_name = rec_name
        self._limit_side_len = int(limit_side_len)
        self._batch_size = int(batch_size)
        self._min_confidence = float(min_confidence)
        self._page_workers = max(1, int(page_workers))

        for name, path in (("detection", det_dir), ("recognition", rec_dir)):
            if path is None or not (path / "inference.onnx").is_file() or not (path / "inference.yml").is_file():
                raise OcrModelUnavailableError(
                    f"Configured OpenVINO OCR {name} model directory is invalid: {path}"
                )
        assert det_dir is not None and rec_dir is not None

        try:
            import openvino as ov
        except ImportError as exc:
            raise OcrModelUnavailableError("openvino is required for OpenVinoSplitOcrEngine.") from exc

        try:
            from paddlex.inference.models.common import ToBatch, ToCHWImage
            from paddlex.inference.models.text_detection.processors import (
                DBPostProcess,
                DetResizeForTest,
                NormalizeImage,
            )
            from paddlex.inference.models.text_recognition.processors import (
                CTCLabelDecode,
                OCRReisizeNormImg,
                ToBatch as RecToBatch,
            )
        except ImportError as exc:
            raise OcrModelUnavailableError(
                "paddlex pre/post processors are required for OpenVinoSplitOcrEngine."
            ) from exc

        self._processor_classes = (
            DetResizeForTest,
            NormalizeImage,
            ToCHWImage,
            ToBatch,
            DBPostProcess,
            OCRReisizeNormImg,
            RecToBatch,
            CTCLabelDecode,
        )

        det_cfg = _load_yaml(det_dir / "inference.yml")
        rec_cfg = _load_yaml(rec_dir / "inference.yml")
        self._det_norm_cfg, self._det_post_cfg = _extract_det_specs(det_cfg)
        self._rec_image_shape, self._rec_char_dict = _extract_rec_specs(rec_cfg)

        self._core = ov.Core()
        self._det_single = _compile_ov_model(
            self._core,
            det_dir / "inference.onnx",
            num_threads=det_threads,
            num_streams=1,
        )
        self._rec_single = _compile_ov_model(
            self._core,
            rec_dir / "inference.onnx",
            num_threads=rec_threads,
            num_streams=1,
        )
        if self._page_workers > 1:
            self._det_parallel = _compile_ov_model(
                self._core,
                det_dir / "inference.onnx",
                num_threads=det_threads,
                num_streams=self._page_workers,
            )
            self._rec_parallel = _compile_ov_model(
                self._core,
                rec_dir / "inference.onnx",
                num_threads=min(det_threads, rec_threads * self._page_workers),
                num_streams=self._page_workers,
            )
            self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
                max_workers=self._page_workers,
                thread_name_prefix="ov-ocr",
            )
        else:
            self._det_parallel = None
            self._rec_parallel = None
            self._executor = None

        self._tls = threading.local()

    def _thread_state(self, *, parallel: bool) -> dict[str, Any]:
        key = "parallel" if parallel and self._det_parallel is not None else "single"
        state = getattr(self._tls, key, None)
        if state is not None:
            return state
        (
            DetResizeForTest,
            NormalizeImage,
            ToCHWImage,
            ToBatch,
            DBPostProcess,
            OCRReisizeNormImg,
            RecToBatch,
            CTCLabelDecode,
        ) = self._processor_classes

        det_model = self._det_parallel if key == "parallel" else self._det_single
        rec_model = self._rec_parallel if key == "parallel" else self._rec_single
        assert det_model is not None and rec_model is not None

        post_cfg = self._det_post_cfg
        state = {
            "det_req": det_model.create_infer_request(),
            "rec_req": rec_model.create_infer_request(),
            "det_resize": DetResizeForTest(
                limit_side_len=self._limit_side_len,
                limit_type="max",
                max_side_limit=4000,
            ),
            "det_norm": NormalizeImage(
                mean=self._det_norm_cfg["mean"],
                std=self._det_norm_cfg["std"],
                scale=self._det_norm_cfg["scale"],
                order=self._det_norm_cfg.get("order", "hwc"),
            ),
            "det_to_chw": ToCHWImage(),
            "to_batch": ToBatch(),
            "det_post": DBPostProcess(
                thresh=float(post_cfg.get("thresh", 0.3)),
                box_thresh=float(post_cfg.get("box_thresh", 0.6)),
                unclip_ratio=float(post_cfg.get("unclip_ratio", 1.5)),
                max_candidates=int(post_cfg.get("max_candidates", 1000)),
                use_dilation=bool(post_cfg.get("use_dilation", False)),
                score_mode=str(post_cfg.get("score_mode", "fast")),
                box_type=str(post_cfg.get("box_type", "quad")),
            ),
            "rec_resize": OCRReisizeNormImg(rec_image_shape=self._rec_image_shape),
            "rec_to_batch": RecToBatch(),
            "rec_post": CTCLabelDecode(character_list=self._rec_char_dict),
        }
        setattr(self._tls, key, state)
        return state

    @property
    def model_name(self) -> str:
        return f"openvino:{self._det_name}+{self._rec_name}"

    def predict(self, image_path: Path) -> list[OcrTokenPrediction]:
        from PIL import Image

        with Image.open(image_path) as source:
            return self.predict_image(source.convert("RGB"))

    def predict_image(self, image: Any) -> list[OcrTokenPrediction]:
        tokens, _timings = self._predict_image_internal(image, parallel=False)
        return tokens

    def predict_image_with_timings(
        self, image: Any, *, parallel: bool = False
    ) -> tuple[list[OcrTokenPrediction], dict[str, float]]:
        return self._predict_image_internal(image, parallel=parallel)

    def _predict_image_internal(
        self, image: Any, *, parallel: bool
    ) -> tuple[list[OcrTokenPrediction], dict[str, float]]:
        t0 = time.perf_counter()
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        height, width = bgr.shape[:2]
        prepare_ms = (time.perf_counter() - t0) * 1000

        state = self._thread_state(parallel=parallel)

        t1 = time.perf_counter()
        resized_imgs, shapes = state["det_resize"](
            imgs=[bgr],
            limit_side_len=self._limit_side_len,
            limit_type="max",
            max_side_limit=4000,
        )
        norm_imgs = state["det_norm"](imgs=resized_imgs)
        chw_imgs = state["det_to_chw"](imgs=norm_imgs)
        det_input = np.ascontiguousarray(state["to_batch"](imgs=chw_imgs)[0], dtype=np.float32)
        det_req = state["det_req"]
        det_req.infer({0: det_input})
        det_out = det_req.get_output_tensor(0).data
        polys_batch, _scores_batch = state["det_post"]([det_out], shapes)
        polygons = list(polys_batch[0]) if polys_batch else []
        detection_ms = (time.perf_counter() - t1) * 1000

        if not polygons:
            return [], {
                "prepare_ms": prepare_ms,
                "detection_ms": detection_ms,
                "crop_ms": 0.0,
                "recognition_ms": 0.0,
                "ocr_total_ms": prepare_ms + detection_ms,
            }

        t2 = time.perf_counter()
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
        crop_ms = (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        rec_req = state["rec_req"]
        candidates: list[tuple[str, float, tuple[int, int, int, int], list[list[int]]]] = []
        for offset in range(0, len(order), self._batch_size):
            indices = order[offset : offset + self._batch_size]
            batch_crops = [crops[i] for i in indices]
            rec_imgs = state["rec_resize"](imgs=batch_crops)
            rec_input = np.ascontiguousarray(state["rec_to_batch"](imgs=rec_imgs)[0], dtype=np.float32)
            rec_req.infer({0: rec_input})
            rec_out = rec_req.get_output_tensor(0).data
            texts, scores = state["rec_post"]([rec_out])
            for idx, raw_text, raw_score in zip(indices, texts, scores, strict=True):
                text = str(raw_text or "").strip()
                conf = float(raw_score or 0.0)
                if text and conf >= self._min_confidence:
                    candidates.append((text, conf, boxes[idx], clean_polys[idx]))
        recognition_ms = (time.perf_counter() - t3) * 1000

        candidates.sort(key=lambda item: (item[2][1], item[2][0], item[2][3]))
        tokens = [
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
        return tokens, {
            "prepare_ms": prepare_ms,
            "detection_ms": detection_ms,
            "crop_ms": crop_ms,
            "recognition_ms": recognition_ms,
            "ocr_total_ms": prepare_ms + detection_ms + crop_ms + recognition_ms,
        }

    def predict_images(self, images: list[Any]) -> list[list[OcrTokenPrediction]]:
        if not images:
            return []
        if len(images) == 1 or self._executor is None:
            return [self.predict_image(img) for img in images]
        futures = [
            self._executor.submit(self._predict_image_internal, img, parallel=True)
            for img in images
        ]
        return [future.result()[0] for future in futures]

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
