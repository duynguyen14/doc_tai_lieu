"""CPU-only split detection/recognition adapter for local Paddle/ONNX assets."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from tools.ocr_benchmark_bundle import digest


def local_model(spec: dict, env: dict, root: Path, engine: str) -> dict:
    value = env.get(spec.get("dir_env", "")) or spec.get("dir")
    if not value:
        raise ValueError("A local model directory is required; model downloads are disabled")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    required = [path / "inference.yml"]
    if engine in {"onnxruntime", "openvino"}:
        required.append(path / "inference.onnx")
    else:
        required += [
            path / "inference.pdiparams",
            path
            / ("inference.json" if (path / "inference.json").is_file() else "inference.pdmodel"),
        ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise ValueError("Missing local artifacts (no download attempted): " + ", ".join(missing))
    files = [p for p in path.rglob("*") if p.is_file()]
    inventory = [
        {"path": p.relative_to(path).as_posix(), "size": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(files)
    ]
    origin = [{"path": item["path"], "sha256": item["sha256"]} for item in inventory]
    if engine in {"onnxruntime", "openvino"} and (path / "conversion.json").is_file():
        conversion = json.loads((path / "conversion.json").read_text(encoding="utf-8"))
        if conversion["onnx_sha256"] != digest(path / "inference.onnx"):
            raise ValueError("Converted ONNX model no longer matches its provenance")
        origin = conversion["source_files"]
    fingerprint = hashlib.sha256(json.dumps(origin, sort_keys=True).encode()).hexdigest()
    return {
        "name": spec["name"],
        "dir": str(path),
        "files": inventory,
        "source_fingerprint": fingerprint,
    }


def prepare_cases(profile: dict, env: dict, root: Path, selected: list[str]) -> list[dict]:
    cases = []
    seen = set()
    for config in profile["configurations"]:
        name = config["id"]
        if (
            not name
            or any(
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                for c in name
            )
            or name in seen
        ):
            raise ValueError("Profile IDs must be unique safe file names")
        seen.add(name)
        if selected and name not in selected:
            continue
        engine = config.get("engine", "paddle_static")
        if engine not in {"paddle_static", "onnxruntime", "openvino"}:
            raise ValueError("Only paddle_static, onnxruntime, and openvino CPU engines are supported")
        for key, default, maximum in [
            ("threads", 4, 128),
            ("detector_threads", config.get("threads", 4), 128),
            ("recognizer_threads", config.get("threads", 4), 128),
            ("batch_size", 8, 256),
            ("limit_side_len", 1280, 8192),
        ]:
            value = config.get(key, default)
            if not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError(f"Invalid {key}")
        case = {
            **config,
            "engine": engine,
            "threads": config.get("threads", 4),
            "detector_threads": config.get("detector_threads", config.get("threads", 4)),
            "recognizer_threads": config.get("recognizer_threads", config.get("threads", 4)),
            "batch_size": config.get("batch_size", 8),
            "limit_side_len": config.get("limit_side_len", 1280),
        }
        case["detector"] = local_model(config["detector"], env, root, engine)
        recognizer = (
            profile["recognizer"]
            if engine == "paddle_static"
            else profile.get("onnx_recognizer", profile["recognizer"])
        )
        case["recognizer"] = local_model(recognizer, env, root, engine)
        cases.append(case)
    if not cases or (set(selected) - {c["id"] for c in cases}):
        raise ValueError("No configurations selected or unknown profile ID")
    if profile.get("baseline_id") not in seen:
        raise ValueError("baseline_id does not exist in the profile")
    if len({c["recognizer"]["source_fingerprint"] for c in cases}) != 1:
        raise ValueError("All configurations must use the same recognizer weights/provenance")
    return cases


def payload(result) -> dict:
    data = getattr(result, "json", result)
    if callable(data):
        data = data()
    if isinstance(data, str):
        data = json.loads(data)
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected OCR result type")
    return data.get("res", data)


def crop_quad(image, polygon):
    import cv2
    import numpy as np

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


class SplitCpuOcr:
    def __init__(self, case: dict):
        from app.models.paddle_ocr_engine import prepare_paddlex_runtime

        prepare_paddlex_runtime(
            SimpleNamespace(
                paddle_pdx_model_source="BOS", paddle_pdx_disable_model_source_check=True
            )
        )
        self.case = case
        self._ov_engine = None
        if case["engine"] == "openvino":
            from app.models.openvino_ocr_engine import OpenVinoSplitOcrEngine

            self._ov_engine = OpenVinoSplitOcrEngine.from_paths(
                det_dir=Path(case["detector"]["dir"]),
                rec_dir=Path(case["recognizer"]["dir"]),
                det_name=case["detector"]["name"],
                rec_name=case["recognizer"]["name"],
                limit_side_len=case["limit_side_len"],
                det_threads=case.get("detector_threads", case["threads"]),
                rec_threads=case.get("recognizer_threads", case["threads"]),
                batch_size=case["batch_size"],
                min_confidence=0.0,
                page_workers=1,
            )
            self.detector = None
            self.recognizer = None
            return

        from paddleocr import TextDetection, TextRecognition

        def settings(stage):
            threads = case.get(f"{stage}_threads", case["threads"])
            options = {
                "device": "cpu",
                "engine": case["engine"],
                "enable_hpi": False,
                "enable_mkldnn": bool(case.get("enable_mkldnn", False)),
                "cpu_threads": threads,
            }
            if case["engine"] == "onnxruntime":
                options["engine_config"] = {
                    "providers": ["CPUExecutionProvider"],
                    "intra_op_num_threads": threads,
                    "inter_op_num_threads": 1,
                }
            return options

        self.detector = TextDetection(
            model_name=case["detector"]["name"],
            model_dir=case["detector"]["dir"],
            limit_side_len=case["limit_side_len"],
            limit_type="max",
            **settings("detector"),
        )
        self.recognizer = TextRecognition(
            model_name=case["recognizer"]["name"],
            model_dir=case["recognizer"]["dir"],
            **settings("recognizer"),
        )

    def predict(self, image) -> tuple[list[dict], dict]:
        if self._ov_engine is not None:
            tokens, timings = self._ov_engine.predict_image_with_timings(image, parallel=False)
            predictions = [
                {
                    "bbox": list(tok.bbox),
                    "text": tok.text,
                    "confidence": float(tok.confidence),
                }
                for tok in tokens
            ]
            return predictions, timings
        import numpy as np

        start = time.perf_counter()
        array = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        preparation = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        results = list(self.detector.predict(array))
        if len(results) != 1:
            raise RuntimeError("Detector returned unexpected page count")
        raw = payload(results[0])
        polygons = list(raw.get("dt_polys", []))
        detection = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        crops = [crop_quad(array, polygon) for polygon in polygons]
        boxes = []
        for polygon in polygons:
            points = np.asarray(polygon)
            x1, y1 = points.min(axis=0)
            x2, y2 = points.max(axis=0)
            boxes.append(
                [
                    max(0, int(x1)),
                    max(0, int(y1)),
                    min(image.width, int(np.ceil(x2))),
                    min(image.height, int(np.ceil(y2))),
                ]
            )
        order = sorted(
            range(len(crops)), key=lambda i: crops[i].shape[1] / max(1, crops[i].shape[0])
        )
        crop_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        predictions = [None] * len(crops)
        batch = self.case["batch_size"]
        for offset in range(0, len(order), batch):
            indices = order[offset : offset + batch]
            outputs = list(self.recognizer.predict([crops[i] for i in indices], batch_size=batch))
            if len(outputs) != len(indices):
                raise RuntimeError("Recognizer returned unexpected crop count")
            for index, result in zip(indices, outputs, strict=True):
                value = payload(result)
                predictions[index] = {
                    "bbox": boxes[index],
                    "text": value["rec_text"],
                    "confidence": float(value["rec_score"]),
                }
        recognition = (time.perf_counter() - start) * 1000
        return predictions, {
            "prepare_ms": preparation,
            "detection_ms": detection,
            "crop_ms": crop_ms,
            "recognition_ms": recognition,
            "ocr_total_ms": preparation + detection + crop_ms + recognition,
        }

    def close(self):
        if self._ov_engine is not None:
            self._ov_engine.close()
            return
        self.recognizer.close()
        self.detector.close()
