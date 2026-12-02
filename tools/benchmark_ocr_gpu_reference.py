"""Compare GPU PaddleOCR reference against a CPU ONNX OCR report on the exact same bundle."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from tools.benchmark_ocr_cpu import summarize_rows
from tools.ocr_benchmark_bundle import digest, resolve, verify
from tools.ocr_benchmark_metrics import evaluate, iou, normalize
from tools.ocr_benchmark_runtime import crop_quad, payload


def compare_page_predictions(
    page: dict,
    gpu_preds: list[dict],
    cpu_preds: list[dict],
) -> dict:
    gpu_eval = evaluate(page, gpu_preds)
    cpu_eval = evaluate(page, cpu_preds)

    matched_iou_sum = 0.0
    exact_text_matches = 0
    matched_count = 0
    unmatched_gpu = 0
    used_cpu: set[int] = set()
    diffs: list[dict] = []

    for g in gpu_preds:
        best_iou = 0.0
        best_idx = -1
        for idx, c in enumerate(cpu_preds):
            if idx in used_cpu:
                continue
            score = iou(g["bbox"], c["bbox"])
            if score > best_iou:
                best_iou = score
                best_idx = idx
        if best_idx >= 0 and best_iou >= 0.5:
            used_cpu.add(best_idx)
            c = cpu_preds[best_idx]
            matched_count += 1
            matched_iou_sum += best_iou
            g_norm = normalize(g["text"])
            c_norm = normalize(c["text"])
            if g_norm == c_norm:
                exact_text_matches += 1
            else:
                diffs.append(
                    {
                        "bbox_gpu": g["bbox"],
                        "bbox_cpu": c["bbox"],
                        "iou": round(best_iou, 4),
                        "gpu_text": g["text"],
                        "cpu_text": c["text"],
                    }
                )
        else:
            unmatched_gpu += 1

    return {
        "page_id": page["id"],
        "document_id": page["document_id"],
        "gpu_token_count": len(gpu_preds),
        "cpu_token_count": len(cpu_preds),
        "matched_tokens_iou50": matched_count,
        "exact_text_matches": exact_text_matches,
        "unmatched_gpu_tokens": unmatched_gpu,
        "unmatched_cpu_tokens": len(cpu_preds) - len(used_cpu),
        "mean_matched_iou": round(matched_iou_sum / matched_count, 5) if matched_count else 0.0,
        "gpu_cer": gpu_eval["cer"],
        "cpu_cer": cpu_eval["cer"],
        "cer_delta_cpu_minus_gpu": cpu_eval["cer"] - gpu_eval["cer"],
        "gpu_digit_exact": gpu_eval["exact_digit_segments"],
        "cpu_digit_exact": cpu_eval["exact_digit_segments"],
        "digit_total": gpu_eval["digit_segments"],
        "text_diffs": diffs[:25],
    }


def compare_reports(data: dict, gpu_rows: list[dict], cpu_report: dict) -> dict:
    gpu_by_page = {r["page_id"]: r for r in gpu_rows if r["repeat"] == 0 and r["status"] == "ok"}
    cpu_by_page = {
        r["page_id"]: r
        for r in cpu_report.get("records", [])
        if r.get("repeat") == 0 and r.get("status") == "ok"
    }
    page_comparisons = []
    for page in data["pages"]:
        pid = page["id"]
        if pid not in gpu_by_page or pid not in cpu_by_page:
            raise ValueError(f"Missing repeat=0 ok record for page {pid}")
        page_comparisons.append(
            compare_page_predictions(
                page,
                gpu_by_page[pid]["predictions"],
                cpu_by_page[pid]["predictions"],
            )
        )
    gpu_summary = summarize_rows(data, gpu_rows)
    cpu_quality = cpu_report["quality"]
    gpu_quality = gpu_summary["quality"]
    total_matched = sum(p["matched_tokens_iou50"] for p in page_comparisons)
    total_exact = sum(p["exact_text_matches"] for p in page_comparisons)
    total_gpu_tokens = sum(p["gpu_token_count"] for p in page_comparisons)
    total_cpu_tokens = sum(p["cpu_token_count"] for p in page_comparisons)
    return {
        "pages_compared": len(page_comparisons),
        "gpu_quality": gpu_quality,
        "cpu_quality": cpu_quality,
        "quality_delta_cpu_minus_gpu": {
            "cer": cpu_quality["cer"] - gpu_quality["cer"],
            "wer": cpu_quality["wer"] - gpu_quality["wer"],
            "reviewed_segment_exact_rate": (
                cpu_quality["reviewed_segment_exact_rate"]
                - gpu_quality["reviewed_segment_exact_rate"]
            ),
            "digit_segment_exact_rate": (
                cpu_quality["digit_segment_exact_rate"]
                - gpu_quality["digit_segment_exact_rate"]
            ),
            "spatial_gt_coverage": (
                cpu_quality["spatial_gt_coverage"] - gpu_quality["spatial_gt_coverage"]
            ),
        },
        "direct_gpu_vs_cpu_token_parity": {
            "gpu_tokens": total_gpu_tokens,
            "cpu_tokens": total_cpu_tokens,
            "matched_tokens_iou50": total_matched,
            "exact_text_matches": total_exact,
            "exact_text_rate_among_matched": (
                total_exact / total_matched if total_matched else 0.0
            ),
            "mean_matched_iou": (
                sum(p["mean_matched_iou"] * p["matched_tokens_iou50"] for p in page_comparisons)
                / total_matched
                if total_matched
                else 0.0
            ),
            "pages_with_zero_cer_delta": sum(
                abs(p["cer_delta_cpu_minus_gpu"]) < 1e-12 for p in page_comparisons
            ),
        },
        "gpu_timings": gpu_summary["timings"],
        "cpu_timings": cpu_report.get("timings"),
        "pages": page_comparisons,
    }


class SplitGpuOcr:
    def __init__(
        self,
        *,
        det_name: str,
        det_dir: Path,
        rec_name: str,
        rec_dir: Path,
        gpu_id: int,
        limit_side_len: int,
        batch_size: int,
    ) -> None:
        os.environ["PADDLE_PDX_MODEL_SOURCE"] = "BOS"
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        import paddle

        if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            raise RuntimeError(f"CUDA GPU {gpu_id} is unavailable in this Python environment")
        from paddleocr import TextDetection, TextRecognition

        self.batch_size = batch_size
        device = "gpu:0"
        self.detector = TextDetection(
            model_name=det_name,
            model_dir=str(det_dir),
            limit_side_len=limit_side_len,
            limit_type="max",
            device=device,
            enable_hpi=False,
        )
        self.recognizer = TextRecognition(
            model_name=rec_name,
            model_dir=str(rec_dir),
            device=device,
            enable_hpi=False,
        )

    def predict(self, image) -> tuple[list[dict], dict]:
        import numpy as np

        start = time.perf_counter()
        array = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        preparation = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        results = list(self.detector.predict(array))
        if len(results) != 1:
            raise RuntimeError("GPU detector returned unexpected page count")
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
        predictions: list[dict] = [None] * len(crops)  # type: ignore[list-item]
        for offset in range(0, len(order), self.batch_size):
            indices = order[offset : offset + self.batch_size]
            outputs = list(
                self.recognizer.predict([crops[i] for i in indices], batch_size=self.batch_size)
            )
            if len(outputs) != len(indices):
                raise RuntimeError("GPU recognizer returned unexpected crop count")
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

    def close(self) -> None:
        self.recognizer.close()
        self.detector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--det-name", default="PP-OCRv6_medium_det")
    parser.add_argument("--det-dir", type=Path, required=True)
    parser.add_argument("--rec-name", default="latin_PP-OCRv5_mobile_rec")
    parser.add_argument("--rec-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--limit-side-len", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cpu-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    data = verify(args.dataset_dir)
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    if not args.cpu_report.is_file():
        parser.error(f"CPU OCR report not found: {args.cpu_report}")

    plan = {
        "execute": args.execute,
        "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"),
        "pages": len(data["pages"]),
        "gpu_id": args.gpu_id,
        "det_dir": str(args.det_dir.resolve()),
        "rec_dir": str(args.rec_dir.resolve()),
        "cpu_report": str(args.cpu_report.resolve()),
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return

    from PIL import Image

    engine = SplitGpuOcr(
        det_name=args.det_name,
        det_dir=args.det_dir.resolve(),
        rec_name=args.rec_name,
        rec_dir=args.rec_dir.resolve(),
        gpu_id=args.gpu_id,
        limit_side_len=args.limit_side_len,
        batch_size=args.batch_size,
    )
    rows: list[dict] = []
    first = resolve(args.dataset_dir, data["pages"][0]["image"])
    try:
        for _ in range(args.warmup):
            with Image.open(first) as source:
                engine.predict(source.convert("RGB"))
        for repeat in range(args.repeats):
            for page in data["pages"]:
                with Image.open(resolve(args.dataset_dir, page["image"])) as source:
                    image = source.convert("RGB")
                try:
                    predictions, timings = engine.predict(image)
                finally:
                    image.close()
                rows.append(
                    {
                        "page_id": page["id"],
                        "document_id": page["document_id"],
                        "repeat": repeat,
                        "status": "ok",
                        "timings": timings,
                        "predictions": predictions,
                        "quality": evaluate(page, predictions),
                    }
                )
    finally:
        engine.close()

    args.output_dir.mkdir(parents=True)
    gpu_report = {
        "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
        "gpu_id": args.gpu_id,
        "det_name": args.det_name,
        "det_dir": str(args.det_dir.resolve()),
        "rec_name": args.rec_name,
        "rec_dir": str(args.rec_dir.resolve()),
        "limit_side_len": args.limit_side_len,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "records": rows,
        **summarize_rows(data, rows),
    }
    (args.output_dir / "gpu_ocr.json").write_text(
        json.dumps(gpu_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cpu_report = json.loads(args.cpu_report.read_text(encoding="utf-8"))
    comp = compare_reports(data, rows, cpu_report)
    (args.output_dir / "gpu_vs_cpu_comparison.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "pages_compared": comp["pages_compared"],
                "gpu_cer": comp["gpu_quality"]["cer"],
                "cpu_cer": comp["cpu_quality"]["cer"],
                "cer_delta": comp["quality_delta_cpu_minus_gpu"]["cer"],
                "gpu_digit_exact": comp["gpu_quality"]["digit_segment_exact_rate"],
                "cpu_digit_exact": comp["cpu_quality"]["digit_segment_exact_rate"],
                "token_parity": comp["direct_gpu_vs_cpu_token_parity"],
                "gpu_mean_ms": comp["gpu_timings"]["ocr_total_ms"]["mean_ms"],
                "cpu_mean_ms": comp["cpu_timings"]["ocr_total_ms"]["mean_ms"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
