"""Offline CPU OCR benchmark on an exported real-data bundle; never starts an API."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

from dotenv import dotenv_values

from tools.benchmark_student_llama import placement_prefix
from tools.ocr_benchmark_bundle import digest, resolve, verify
from tools.ocr_benchmark_metrics import aggregate, evaluate, latency
from tools.ocr_benchmark_runtime import prepare_cases

ROOT = Path(__file__).resolve().parents[1]


def rss_mib() -> float | None:
    if sys.platform == "linux":
        try:
            return (
                int(Path("/proc/self/statm").read_text().split()[1])
                * os.sysconf("SC_PAGE_SIZE")
                / 1024**2
            )
        except OSError:
            return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in [
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                ]
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        if psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return counters.WorkingSetSize / 1024**2
    return None


def summarize_rows(data: dict, rows: list[dict]) -> dict:
    successful = [row for row in rows if row["status"] == "ok"]
    scores = [row["quality"] for row in successful if row["repeat"] == 0]
    result = {
        "measured_pages": len(rows),
        "failed_pages": len(rows) - len(successful),
        "quality_pages": len(scores),
        "expected_unique_pages": len(data["pages"]),
        "quality": aggregate(scores),
        "timings": {
            key: latency([r["timings"][key] for r in successful])
            for key in ["prepare_ms", "detection_ms", "crop_ms", "recognition_ms", "ocr_total_ms"]
        },
    }
    by_doc = defaultdict(list)
    for row in successful:
        by_doc[(row["document_id"], row["repeat"])].append(row)
    document_times, complete_two_page = [], []
    for doc in data["documents"]:
        expected = sum(p["document_id"] == doc["id"] for p in data["pages"])
        for (key, _repeat), items in by_doc.items():
            if key != doc["id"] or len(items) != expected:
                continue
            elapsed = sum(row["timings"]["ocr_total_ms"] for row in items)
            document_times.append(elapsed)
            if doc["page_count"] == 2 and expected == 2:
                complete_two_page.append(elapsed)
    result["reviewed_pages_per_document_latency"] = latency(document_times)
    result["fully_reviewed_two_page_ocr_latency"] = latency(complete_two_page)
    return result


def worker(args) -> int:
    from PIL import Image

    from tools.ocr_benchmark_runtime import SplitCpuOcr

    case = json.loads(args.worker.read_text(encoding="utf-8"))
    data = verify(args.dataset_dir)
    for model in [case["detector"], case["recognizer"]]:
        for item in model["files"]:
            path = resolve(Path(model["dir"]), item["path"])
            if not path.is_file() or digest(path) != item["sha256"]:
                raise ValueError("Local model changed after preflight; no runtime was initialized")
    start = time.perf_counter()
    engine = SplitCpuOcr(case)
    initialization = (time.perf_counter() - start) * 1000
    rows, samples = [], []
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.1):
            samples.append({"at_unix": time.time(), "rss_mib": rss_mib()})

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    report = {
        "config": case,
        "status": "running",
        "initialization_ms": initialization,
        "input_scope": "exact reviewed page images; no PDF render/orientation/classification/LLM",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rss_samples": samples,
        "records": rows,
    }
    first = resolve(args.dataset_dir, data["pages"][0]["image"])
    try:
        for _ in range(args.warmup):
            with Image.open(first) as source:
                engine.predict(source.convert("RGB"))
        report["rss_after_warmup_mib"] = rss_mib()
        for repeat in range(args.repeats):
            for page in data["pages"]:
                record = {
                    "page_id": page["id"],
                    "document_id": page["document_id"],
                    "repeat": repeat,
                }
                try:
                    started = time.perf_counter()
                    with Image.open(resolve(args.dataset_dir, page["image"])) as source:
                        image = source.convert("RGB")
                    record["image_load_ms"] = (time.perf_counter() - started) * 1000
                    try:
                        predictions, timings = engine.predict(image)
                    finally:
                        image.close()
                    record.update(
                        status="ok",
                        timings=timings,
                        predictions=predictions,
                        quality=evaluate(page, predictions),
                    )
                except Exception as exc:
                    record.update(
                        status="error", error_type=type(exc).__name__, error=str(exc)[:1000]
                    )
                rows.append(record)
                print(
                    json.dumps(
                        {
                            "case": case["id"],
                            "repeat": repeat,
                            "page": page["id"],
                            "status": record["status"],
                            "ocr_ms": record.get("timings", {}).get("ocr_total_ms"),
                            "detection_ms": record.get("timings", {}).get("detection_ms"),
                            "recognition_ms": record.get("timings", {}).get("recognition_ms"),
                        }
                    ),
                    flush=True,
                )
        report.update(summarize_rows(data, rows))
        report["status"] = "ok" if report["failed_pages"] == 0 else "failed"
    finally:
        stop.set()
        thread.join(timeout=2)
        report["rss_final_mib"] = rss_mib()
        values = [sample["rss_mib"] for sample in samples if sample["rss_mib"] is not None]
        report["rss_peak_sampled_mib"] = max(values) if values else report["rss_final_mib"]
        engine.close()
        (args.output_dir / f"{case['id']}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0 if report["status"] == "ok" else 1


def comparison(
    results: list[dict], baseline_id: str, target_ms: float, max_cer_regression: float
) -> list[dict]:
    baseline = next(
        (
            r
            for r in results
            if r.get("config", {}).get("id") == baseline_id and r.get("status") == "ok"
        ),
        None,
    )
    rows = []
    for result in results:
        row = {
            "case": result["config"]["id"],
            "status": result["status"],
            **{
                key: result["config"].get(key)
                for key in ["engine", "threads", "batch_size", "limit_side_len"]
            },
        }
        for stage in ["detector", "recognizer"]:
            row[f"{stage}_threads"] = result["config"].get(
                f"{stage}_threads", result["config"].get("threads", 4)
            )
        if result["status"] == "ok":
            row.update(
                cer=result["quality"]["cer"],
                digit_exact=result["quality"]["digit_segment_exact_rate"],
                ocr_page_p95_ms=result["timings"]["ocr_total_ms"]["p95_ms"],
                fully_reviewed_two_page_p95_ms=result["fully_reviewed_two_page_ocr_latency"][
                    "p95_ms"
                ],
                rss_peak_mib=result.get("rss_peak_sampled_mib"),
                detection_mean_ms=result["timings"]["detection_ms"]["mean_ms"],
                recognition_mean_ms=result["timings"]["recognition_ms"]["mean_ms"],
                ocr_mean_ms=result["timings"]["ocr_total_ms"]["mean_ms"],
            )
            measured = row["fully_reviewed_two_page_p95_ms"]
            row["two_page_speed_goal"] = (
                "NOT_EVALUATED"
                if measured is None
                else ("PASS" if measured <= target_ms else "FAIL")
            )
            if baseline and result["quality_pages"] == result["expected_unique_pages"]:
                row["quality_vs_baseline"] = (
                    "PASS"
                    if (
                        row["cer"] <= baseline["quality"]["cer"] + max_cer_regression
                        and row["digit_exact"] >= baseline["quality"]["digit_segment_exact_rate"]
                        and result["quality"]["spatial_gt_coverage"]
                        >= baseline["quality"]["spatial_gt_coverage"]
                    )
                    else "FAIL"
                )
            else:
                row["quality_vs_baseline"] = "NOT_EVALUATED"
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--profile", type=Path, default=ROOT / "config/ocr_cpu_benchmark.example.json"
    )
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/ocr_cpu_benchmark")
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--numa-node", type=int)
    parser.add_argument("--cpu-cores")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Invalid warmup/repeats")
    if args.worker:
        raise SystemExit(worker(args))
    try:
        numa_prefix = placement_prefix(args.numa_node, args.cpu_cores)
    except ValueError as exc:
        parser.error(str(exc))
    data = verify(args.dataset_dir)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    env = dict(dotenv_values(args.env_file)) if args.env_file.is_file() else {}
    cases = prepare_cases(profile, env, ROOT, args.cases)
    print(
        json.dumps(
            {
                "documents": len(data["documents"]),
                "reviewed_pages": len(data["pages"]),
                "cases": [c["id"] for c in cases],
                "dry_run": args.dry_run,
            },
            indent=2,
        )
    )
    if args.dry_run:
        print(
            "DRY RUN: bundle/model files and hashes checked; "
            "no native runtime imported, model loaded or data written."
        )
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "dataset_manifest_sha256": digest(args.dataset_dir / "manifest.json"),
        "profile_sha256": digest(args.profile),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "host": platform.node(),
        "documents": len(data["documents"]),
        "reviewed_pages": len(data["pages"]),
        "warmup_excluded": args.warmup,
        "repeats": args.repeats,
        "numa_node": args.numa_node,
        "cpu_cores": args.cpu_cores,
        "models_downloaded": False,
        "api_started": False,
        "notes": [
            "Sequential OCR only, on exact reviewed images; PDF render/orientation excluded.",
            "CER/WER preserve case, accents and digits. "
            "IoU50 is diagnostic and depends on review segmentation.",
            "Digit-segment exact rate is not passport/date field accuracy. "
            "No KIE field labels are assumed.",
            "Quality uses first measured repeat per page. "
            "Memory is sampled process RSS, not system RAM.",
        ],
        "versions": {},
        "results": [],
    }
    for name in ["paddleocr", "paddlex", "paddlepaddle", "onnxruntime", "opencv-contrib-python"]:
        try:
            summary["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            summary["versions"][name] = "MISSING"
    for case in cases:
        spec = args.output_dir / f"{case['id']}.config.json"
        spec.write_text(json.dumps(case, indent=2), encoding="utf-8")
        process_env = os.environ.copy()
        worker_threads = max(
            case["threads"],
            case.get("detector_threads", case["threads"]),
            case.get("recognizer_threads", case["threads"]),
        )
        process_env.update(
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS=str(worker_threads),
            MKL_NUM_THREADS=str(worker_threads),
            OPENBLAS_NUM_THREADS=str(worker_threads),
        )
        command = numa_prefix + [
            sys.executable,
            "-m",
            "tools.benchmark_ocr_cpu",
            "--worker",
            str(spec.resolve()),
            "--dataset-dir",
            str(args.dataset_dir.resolve()),
            "--output-dir",
            str(args.output_dir.resolve()),
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
        ]
        with (args.output_dir / f"{case['id']}.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command, cwd=ROOT, env=process_env, stdout=log, stderr=subprocess.STDOUT
            )
        result_path = args.output_dir / f"{case['id']}.json"
        result = (
            json.loads(result_path.read_text(encoding="utf-8"))
            if result_path.exists()
            else {"config": case, "status": "failed", "error": "Worker failed; see its log"}
        )
        if completed.returncode:
            result["status"] = "failed"
        summary["results"].append(result)
        print(f"{case['id']}: {result['status']}", flush=True)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    summary["comparison"] = comparison(
        summary["results"],
        profile["baseline_id"],
        profile.get("two_page_target_ms", 7000),
        profile.get("max_cer_regression", 0.005),
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = [
        "case",
        "status",
        "engine",
        "threads",
        "detector_threads",
        "recognizer_threads",
        "batch_size",
        "limit_side_len",
        "cer",
        "digit_exact",
        "ocr_page_p95_ms",
        "detection_mean_ms",
        "recognition_mean_ms",
        "ocr_mean_ms",
        "fully_reviewed_two_page_p95_ms",
        "rss_peak_mib",
        "two_page_speed_goal",
        "quality_vs_baseline",
    ]
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary["comparison"])
    print(f"Reports: {args.output_dir}")
    raise SystemExit(1 if any(r["status"] != "ok" for r in summary["results"]) else 0)


if __name__ == "__main__":
    main()
