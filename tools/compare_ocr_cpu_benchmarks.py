"""Compare separate CPU runs only when they used the same reviewed dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.benchmark_ocr_cpu import comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    if len({r["dataset_manifest_sha256"] for r in reports}) != 1:
        parser.error("Cannot compare different dataset snapshots")
    if (
        len(
            {
                (r["platform"], r["host"], r["logical_cpus"], r["repeats"], r["warmup_excluded"])
                for r in reports
            }
        )
        != 1
    ):
        parser.error("Use the same platform, repetitions and warmup for a fair comparison")
    results = [result for report in reports for result in report["results"]]
    if len({r["config"]["recognizer"]["source_fingerprint"] for r in results}) != 1:
        parser.error(
            "Recognizer weights/provenance differ. "
            "Export the same native recognizer with tools.export_ocr_onnx first."
        )
    if len({r["config"]["id"] for r in results}) != len(results):
        parser.error("Duplicate configuration IDs")
    if not any(r["config"]["id"] == args.baseline_id and r["status"] == "ok" for r in results):
        parser.error("Successful baseline not found")
    if args.output.exists():
        parser.error("Output already exists")
    summary = {
        "dataset_manifest_sha256": reports[0]["dataset_manifest_sha256"],
        "baseline_id": args.baseline_id,
        "comparison": comparison(results, args.baseline_id, 7000, 0.005),
        "note": "Verify recognizer weights/provenance before attributing differences "
        "to the detector or runtime. No model is selected or deployed automatically.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["comparison"], indent=2))


if __name__ == "__main__":
    main()
