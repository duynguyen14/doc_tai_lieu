"""Benchmark 1-pass 250-DPI Paddle Vision vs 2-pass 100-DPI ONNX Batch Vision on real PDFs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.config import DevicePreference, Settings
from app.models.ocr_preprocessing import orientation_probe
from app.models.onnx_page_classifier import OnnxPageClassifier
from app.models.paddle_orientation import OrientationPrediction, PaddleOrientationClassifier
from app.services.pdf_renderer import PdfRenderer
from tools.ocr_benchmark_bundle import resolve, verify
from tools.ocr_benchmark_metrics import latency

ORIENTATION_LABELS = (0, 90, 180, 270)


def preprocess_orientation_bgr(image: Image.Image, *, short_side: int = 256, crop_size: int = 224) -> np.ndarray:
    """Match PP-LCNet_x1_0_doc_ori inference.yml preprocessing (BGR, short=256, crop=224)."""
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
    def __init__(
        self,
        model_path: Path,
        *,
        min_confidence: float = 0.80,
        threads: int = 8,
    ) -> None:
        import onnxruntime as ort

        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX orientation model not found: {model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._min_confidence = min_confidence

    def predict_images(self, images: list[Image.Image]) -> list[OrientationPrediction]:
        if not images:
            return []
        batch = np.stack([preprocess_orientation_bgr(img) for img in images], axis=0)
        raw = self._session.run(None, {self._input_name: batch})[0]
        scores = np.asarray(raw, dtype=np.float32)
        # Apply softmax if outputs are logits rather than probabilities.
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


def render_selected_pages(pdf_path: Path, page_numbers: list[int], *, dpi: int) -> dict[int, Image.Image]:
    if not page_numbers:
        return {}
    import pymupdf

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    result: dict[int, Image.Image] = {}
    doc = pymupdf.open(pdf_path)
    try:
        for page_number in page_numbers:
            page = doc.load_page(page_number - 1)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            result[page_number] = Image.frombytes(
                "RGB", (pixmap.width, pixmap.height), pixmap.samples
            )
    finally:
        doc.close()
    return result


def run_one_pass(
    pdf_path: Path,
    *,
    renderer: PdfRenderer,
    orientation: PaddleOrientationClassifier,
    classifier: OnnxPageClassifier,
    settings: Settings,
) -> dict:
    t0 = time.perf_counter()
    rendered = renderer.render(pdf_path, include_png_bytes=False)
    render_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    oriented_images: list[Image.Image] = []
    angles: list[int] = []
    try:
        for page in rendered:
            src = page.pil_image.convert("RGB")
            probe, _ = orientation_probe(
                src,
                thumbnail_max_side=settings.ocr_content_thumbnail_max_side,
                padding_ratio=settings.ocr_content_padding_ratio,
                min_components=settings.ocr_content_min_components,
                min_content_area_ratio=settings.ocr_content_min_area_ratio,
                max_crop_area_ratio=settings.ocr_content_max_crop_area_ratio,
            )
            pred = orientation.predict_image(probe)
            probe.close()
            angles.append(pred.angle)
            if pred.angle:
                rotated = src.rotate(pred.angle, expand=True, fillcolor="white")
                src.close()
                oriented_images.append(rotated)
            else:
                oriented_images.append(src)
        orientation_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        cls_preds = classifier.predict_images(oriented_images, top_k=1)
        classification_ms = (time.perf_counter() - t2) * 1000
    finally:
        for img in oriented_images:
            img.close()

    return {
        "page_count": len(rendered),
        "angles": angles,
        "labels": [p.label.value for p in cls_preds],
        "render_ms": render_ms,
        "orientation_ms": orientation_ms,
        "classification_ms": classification_ms,
        "total_vision_ms": render_ms + orientation_ms + classification_ms,
    }


def run_two_pass(
    pdf_path: Path,
    *,
    low_renderer: PdfRenderer,
    orientation: OnnxOrientationClassifier,
    classifier: OnnxPageClassifier,
    target_types: set[str],
    high_dpi: int = 250,
    use_probe: bool = False,
    settings: Settings | None = None,
) -> dict:
    t0 = time.perf_counter()
    rendered_low = low_renderer.render(pdf_path, include_png_bytes=False)
    render_low_ms = (time.perf_counter() - t0) * 1000

    low_images = [p.pil_image.convert("RGB") for p in rendered_low]
    oriented_low: list[Image.Image] = []
    high_images: dict[int, Image.Image] = {}
    try:
        t1 = time.perf_counter()
        if use_probe and settings is not None:
            probes = []
            for img in low_images:
                probe, _ = orientation_probe(
                    img,
                    thumbnail_max_side=settings.ocr_content_thumbnail_max_side,
                    padding_ratio=settings.ocr_content_padding_ratio,
                    min_components=settings.ocr_content_min_components,
                    min_content_area_ratio=settings.ocr_content_min_area_ratio,
                    max_crop_area_ratio=settings.ocr_content_max_crop_area_ratio,
                )
                probes.append(probe)
            ori_preds = orientation.predict_images(probes)
            for p in probes:
                p.close()
        else:
            ori_preds = orientation.predict_images(low_images)
        angles = [p.angle for p in ori_preds]
        for img, angle in zip(low_images, angles, strict=True):
            if angle:
                oriented_low.append(img.rotate(angle, expand=True, fillcolor="white"))
                img.close()
            else:
                oriented_low.append(img)
        orientation_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        cls_preds = classifier.predict_images(oriented_low, top_k=1)
        classification_ms = (time.perf_counter() - t2) * 1000

        labels = [p.label.value for p in cls_preds]
        target_pages = [
            idx + 1 for idx, label in enumerate(labels) if label in target_types
        ]
        t3 = time.perf_counter()
        high_images = render_selected_pages(pdf_path, target_pages, dpi=high_dpi)
        for pno, img in list(high_images.items()):
            angle = angles[pno - 1]
            if angle:
                high_images[pno] = img.rotate(angle, expand=True, fillcolor="white")
                img.close()
        render_high_ms = (time.perf_counter() - t3) * 1000
    finally:
        for img in oriented_low:
            try:
                img.close()
            except Exception:
                pass
        for img in high_images.values():
            try:
                img.close()
            except Exception:
                pass

    return {
        "page_count": len(rendered_low),
        "target_pages": target_pages,
        "angles": angles,
        "labels": labels,
        "render_low_ms": render_low_ms,
        "render_high_ms": render_high_ms,
        "render_ms": render_low_ms + render_high_ms,
        "orientation_ms": orientation_ms,
        "classification_ms": classification_ms,
        "total_vision_ms": render_low_ms + render_high_ms + orientation_ms + classification_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--classifier-model", type=Path, required=True)
    parser.add_argument("--classifier-labels", type=Path, required=True)
    parser.add_argument("--paddle-ori-dir", type=Path, required=True)
    parser.add_argument("--onnx-ori-model", type=Path, required=True)
    parser.add_argument("--low-dpi", type=int, default=100)
    parser.add_argument("--high-dpi", type=int, default=250)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    data = verify(args.dataset_dir)
    if args.output.exists():
        parser.error("Output file already exists")
    pdfs = [
        (doc["id"], doc["original_filename"], resolve(args.dataset_dir, doc["pdf"]))
        for doc in data["documents"]
    ]
    print(json.dumps({"execute": args.execute, "pdfs": len(pdfs), "low_dpi": args.low_dpi}), flush=True)
    if not args.execute:
        return

    settings = Settings(
        ocr_orientation_model_dir=args.paddle_ori_dir.resolve(),
        ocr_cpu_threads=args.threads,
    )
    target_types = {"DIPLOMATIC_NOTE", "APPLICANT_TABLE", "APPLICANT_LIST", "PASSPORT_FRONT"}
    high_renderer = PdfRenderer(dpi=args.high_dpi, max_pages=100, max_render_pixels=25_000_000)
    low_renderer = PdfRenderer(dpi=args.low_dpi, max_pages=100, max_render_pixels=25_000_000)
    paddle_ori = PaddleOrientationClassifier(settings, device="cpu")
    onnx_ori = OnnxOrientationClassifier(
        args.onnx_ori_model.resolve(),
        min_confidence=settings.ocr_orientation_min_confidence,
        threads=args.threads,
    )
    classifier = OnnxPageClassifier(
        model_path=args.classifier_model.resolve(),
        labels_path=args.classifier_labels.resolve(),
        device=DevicePreference.CPU,
        gpu_device_id=0,
        allow_cpu_fallback=True,
    )

    # Warmup on first PDF (not timed)
    _ = run_one_pass(pdfs[0][2], renderer=high_renderer, orientation=paddle_ori, classifier=classifier, settings=settings)
    _ = run_two_pass(pdfs[0][2], low_renderer=low_renderer, orientation=onnx_ori, classifier=classifier, target_types=target_types, high_dpi=args.high_dpi)

    records = []
    total_pages = 0
    angle_matches = 0
    label_matches = 0
    target_set_matches = 0
    mismatches = []

    for doc_id, filename, pdf_path in pdfs:
        one = run_one_pass(
            pdf_path,
            renderer=high_renderer,
            orientation=paddle_ori,
            classifier=classifier,
            settings=settings,
        )
        two = run_two_pass(
            pdf_path,
            low_renderer=low_renderer,
            orientation=onnx_ori,
            classifier=classifier,
            target_types=target_types,
            high_dpi=args.high_dpi,
        )
        total_pages += one["page_count"]
        one_targets = [i + 1 for i, l in enumerate(one["labels"]) if l in target_types]
        if one_targets == two["target_pages"]:
            target_set_matches += 1
        for i in range(one["page_count"]):
            a_ok = one["angles"][i] == two["angles"][i]
            l_ok = one["labels"][i] == two["labels"][i]
            angle_matches += int(a_ok)
            label_matches += int(l_ok)
            if not a_ok or not l_ok:
                mismatches.append(
                    {
                        "document": filename,
                        "page_number": i + 1,
                        "one_angle": one["angles"][i],
                        "two_angle": two["angles"][i],
                        "one_label": one["labels"][i],
                        "two_label": two["labels"][i],
                    }
                )
        records.append({"id": doc_id, "filename": filename, "one_pass": one, "two_pass": two})

    report = {
        "pdfs": len(records),
        "total_pages": total_pages,
        "low_dpi": args.low_dpi,
        "high_dpi": args.high_dpi,
        "threads": args.threads,
        "parity": {
            "angle_matches": angle_matches,
            "label_matches": label_matches,
            "total_pages": total_pages,
            "target_set_matches_docs": target_set_matches,
            "mismatches": mismatches,
        },
        "one_pass_latency": {
            k: latency([r["one_pass"][k] for r in records])
            for k in ["render_ms", "orientation_ms", "classification_ms", "total_vision_ms"]
        },
        "two_pass_latency": {
            k: latency([r["two_pass"][k] for r in records])
            for k in [
                "render_low_ms",
                "render_high_ms",
                "render_ms",
                "orientation_ms",
                "classification_ms",
                "total_vision_ms",
            ]
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "pdfs": len(records),
                "total_pages": total_pages,
                "parity": report["parity"],
                "one_pass_mean_ms": {
                    k: round(v["mean_ms"], 1) for k, v in report["one_pass_latency"].items()
                },
                "two_pass_mean_ms": {
                    k: round(v["mean_ms"], 1) for k, v in report["two_pass_latency"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
