"""End-to-end real PDF benchmark comparing CPU API (18002) against GPU API (8002)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

from tools.ocr_benchmark_bundle import resolve, verify
from tools.ocr_benchmark_metrics import latency


def flatten_business(value: Any, prefix: str = "$") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for k in sorted(value):
            out.update(flatten_business(value[k], f"{prefix}.{k}"))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            out.update(flatten_business(item, f"{prefix}[{i}]"))
    else:
        out[prefix] = value
    return out


def compare_e2e_outputs(gpu_body: dict[str, Any], cpu_body: dict[str, Any]) -> dict[str, Any]:
    gpu_ms = gpu_body.get("multi_source_output") or {}
    cpu_ms = cpu_body.get("multi_source_output") or {}
    gpu_compact = gpu_body.get("compact_model_output") or {}
    cpu_compact = cpu_body.get("compact_model_output") or {}

    gf = flatten_business(gpu_ms)
    cf = flatten_business(cpu_ms)
    all_keys = sorted(set(gf) | set(cf))
    diffs = [
        {"path": k, "gpu": gf.get(k), "cpu": cf.get(k)}
        for k in all_keys
        if (k in gf) != (k in cf) or gf.get(k) != cf.get(k)
    ]

    gpu_pass = gpu_body.get("passport_results") or []
    cpu_pass = cpu_body.get("passport_results") or []
    gpu_pass_nums = [p.get("fields", {}).get("document_number") for p in gpu_pass]
    cpu_pass_nums = [p.get("fields", {}).get("document_number") for p in cpu_pass]

    return {
        "multi_source_exact_match": gpu_ms == cpu_ms,
        "compact_model_exact_match": gpu_compact == cpu_compact,
        "applicant_count_gpu": len((gpu_ms.get("applicants") or [])),
        "applicant_count_cpu": len((cpu_ms.get("applicants") or [])),
        "applicant_count_match": len((gpu_ms.get("applicants") or []))
        == len((cpu_ms.get("applicants") or [])),
        "passport_numbers_match": gpu_pass_nums == cpu_pass_nums,
        "passport_count_gpu": len(gpu_pass),
        "passport_count_cpu": len(cpu_pass),
        "multi_source_total_fields": len(all_keys),
        "multi_source_diff_count": len(diffs),
        "multi_source_diffs": diffs[:25],
    }


def call_debug_endpoint(
    client: httpx.Client,
    url: str,
    pdf_path: Path,
    filename: str,
    *,
    api_key: str | None = None,
    api_key_header: str = "X-API-Key",
) -> tuple[dict[str, Any], float]:
    headers: dict[str, str] = {}
    if api_key:
        headers[api_key_header] = api_key
    t0 = time.perf_counter()
    with pdf_path.open("rb") as f:
        resp = client.post(
            url,
            files={"file": (filename, f, "application/pdf")},
            headers=headers,
        )
    wall_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    return resp.json(), wall_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--gpu-url", default="http://127.0.0.1:8002/api/v1/document-extractions/debug")
    parser.add_argument("--cpu-url", default="http://127.0.0.1:18002/api/v1/document-extractions/debug")
    parser.add_argument("--gpu-api-key", default=None)
    parser.add_argument("--cpu-api-key", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    data = verify(args.dataset_dir)
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    docs = data["documents"]
    if args.limit is not None:
        docs = docs[: args.limit]
    pdfs = [(d["id"], d["original_filename"], resolve(args.dataset_dir, d["pdf"])) for d in docs]
    print(json.dumps({"execute": args.execute, "pdfs": len(pdfs), "gpu_url": args.gpu_url, "cpu_url": args.cpu_url}), flush=True)
    if not args.execute:
        return

    args.output_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    timing_keys = [
        "render_ms",
        "orientation_ms",
        "classification_ms",
        "ocr_ms",
        "passport_mrz_ms",
        "reconstruction_ms",
        "extraction_ms",
        "total_ms",
    ]
    with httpx.Client(timeout=args.timeout) as client:
        for idx, (doc_id, filename, pdf_path) in enumerate(pdfs, start=1):
            gpu_body, gpu_wall = call_debug_endpoint(
                client, args.gpu_url, pdf_path, filename, api_key=args.gpu_api_key
            )
            cpu_body, cpu_wall = call_debug_endpoint(
                client, args.cpu_url, pdf_path, filename, api_key=args.cpu_api_key
            )
            comp = compare_e2e_outputs(gpu_body, cpu_body)
            rec = {
                "id": doc_id,
                "filename": filename,
                "page_count": cpu_body.get("page_count"),
                "ocr_target_pages": sum(
                    1
                    for p in cpu_body.get("pages", [])
                    if p.get("ocr_token_count", 0) > 0
                ),
                "gpu_wall_ms": round(gpu_wall, 1),
                "cpu_wall_ms": round(cpu_wall, 1),
                "gpu_timings": gpu_body.get("timings"),
                "cpu_timings": cpu_body.get("timings"),
                "comparison": comp,
            }
            records.append(rec)
            print(
                json.dumps(
                    {
                        "completed": idx,
                        "total": len(pdfs),
                        "filename": filename,
                        "pages": rec["page_count"],
                        "ocr_pages": rec["ocr_target_pages"],
                        "passports": comp["passport_count_cpu"],
                        "gpu_ms": round(gpu_body["timings"]["total_ms"], 1),
                        "cpu_ms": round(cpu_body["timings"]["total_ms"], 1),
                        "cpu_ocr_ms": round(cpu_body["timings"]["ocr_ms"], 1),
                        "cpu_llm_ms": round(cpu_body["timings"]["extraction_ms"], 1),
                        "multi_source_match": comp["multi_source_exact_match"],
                        "diffs": comp["multi_source_diff_count"],
                    }
                ),
                flush=True,
            )

    summary = {
        "pdfs": len(records),
        "total_pages": sum(r["page_count"] or 0 for r in records),
        "multi_source_exact_matches": sum(
            r["comparison"]["multi_source_exact_match"] for r in records
        ),
        "compact_model_exact_matches": sum(
            r["comparison"]["compact_model_exact_match"] for r in records
        ),
        "applicant_count_matches": sum(
            r["comparison"]["applicant_count_match"] for r in records
        ),
        "passport_numbers_matches": sum(
            r["comparison"]["passport_numbers_match"] for r in records
        ),
        "gpu_latency": {
            k: latency([float(r["gpu_timings"][k]) for r in records]) for k in timing_keys
        },
        "cpu_latency": {
            k: latency([float(r["cpu_timings"][k]) for r in records]) for k in timing_keys
        },
        "gpu_wall_latency": latency([r["gpu_wall_ms"] for r in records]),
        "cpu_wall_latency": latency([r["cpu_wall_ms"] for r in records]),
        "records": records,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "pdfs": summary["pdfs"],
                "total_pages": summary["total_pages"],
                "multi_source_exact_matches": summary["multi_source_exact_matches"],
                "applicant_count_matches": summary["applicant_count_matches"],
                "passport_numbers_matches": summary["passport_numbers_matches"],
                "gpu_mean_total_ms": round(summary["gpu_latency"]["total_ms"]["mean_ms"], 1),
                "cpu_mean_total_ms": round(summary["cpu_latency"]["total_ms"]["mean_ms"], 1),
                "cpu_p50_total_ms": round(summary["cpu_latency"]["total_ms"]["p50_ms"], 1),
                "cpu_p95_total_ms": round(summary["cpu_latency"]["total_ms"]["p95_ms"], 1),
                "cpu_stage_means_ms": {
                    k: round(summary["cpu_latency"][k]["mean_ms"], 1) for k in timing_keys
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
