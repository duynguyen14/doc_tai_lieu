"""Measure CPU API timings sequentially after an optional warm-up request."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import httpx

from app.core.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--url", help="Defaults to the local CPU debug endpoint")
    parser.add_argument("--output", type=Path, default=Path("output/benchmark-cpu.json"))
    args = parser.parse_args()
    if args.requests < 1 or args.warmup < 0:
        parser.error("--requests must be positive; --warmup cannot be negative")
    settings = Settings()
    url = args.url or f"http://127.0.0.1:{settings.cpu_api_port}{settings.api_prefix}/document-extractions/debug"
    headers = {settings.production_api_key_header: settings.production_api_key} if settings.production_api_key else {}
    records = []
    with httpx.Client(timeout=1800, headers=headers) as client:
        for index in range(args.requests + args.warmup):
            with args.pdf.open("rb") as stream:
                started = time.perf_counter()
                response = client.post(url, files={"file": (args.pdf.name, stream, "application/pdf")})
                elapsed = (time.perf_counter() - started) * 1000
            response.raise_for_status()
            payload = response.json()
            row = {"client_ms": round(elapsed, 3), "timings": payload["timings"],
                   "pages": payload["page_count"], "applicants": len(payload["multi_source_output"]["applicants"]),
                   "warnings": payload.get("warnings", [])}
            print("WARMUP" if index < args.warmup else f"TEST {index - args.warmup + 1}", json.dumps(row))
            if index >= args.warmup:
                records.append(row)
    summary = {"requests": records, "mean_ms": statistics.mean(r["client_ms"] for r in records),
               "median_ms": statistics.median(r["client_ms"] for r in records)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark saved: {args.output}")


if __name__ == "__main__":
    main()
