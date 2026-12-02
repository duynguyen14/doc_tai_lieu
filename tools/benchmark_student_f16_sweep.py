"""Serial F16 pilots, followed by a full real-test comparison on the best pilot."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from tools.benchmark_student_llama import server_command
from tools.export_student_gguf import model_inventory
from tools.ocr_benchmark_bundle import digest

PROFILES = [
    ("f16-t16-auto", ["--threads", "16", "--batch-threads", "16"]),
    (
        "f16-t8-numa0",
        [
            "--threads",
            "8",
            "--batch-threads",
            "16",
            "--numa-node",
            "0",
            "--cpu-cores",
            "0-15",
            "--load-mode",
            "none",
        ],
    ),
    (
        "f16-t16-numa0",
        [
            "--threads",
            "16",
            "--batch-threads",
            "16",
            "--numa-node",
            "0",
            "--cpu-cores",
            "0-15",
            "--load-mode",
            "none",
        ],
    ),
    (
        "f16-t16-numa1",
        [
            "--threads",
            "16",
            "--batch-threads",
            "16",
            "--numa-node",
            "1",
            "--cpu-cores",
            "20-35",
            "--load-mode",
            "none",
        ],
    ),
]


def choose_profile(reports):
    eligible = [r for r in reports if r["no_regression_gate"] == "PASS_ON_TEST_SET"]
    return min(eligible or reports, key=lambda r: r["mean_ms"]), bool(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "dataset-file",
        "model-dir",
        "gguf-dir",
        "llama-server",
        "gpu-project-root",
        "output-dir",
    ]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-url", default="http://127.0.0.1:8005")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists() and not args.resume:
        parser.error("Choose a new output directory or explicitly --resume completed trials")
    export = json.loads((args.gguf_dir / "export.json").read_text())
    if export.get("output_type") != "F16":
        parser.error("This sweep requires an unquantized F16 export")
    common = [sys.executable, "-m", "tools.benchmark_student_llama"]
    for key in ["dataset_file", "model_dir", "gguf_dir", "llama_server", "gpu_project_root"]:
        common += ["--" + key.replace("_", "-"), str(getattr(args, key).resolve())]
    common += ["--gpu-url", args.gpu_url, "--cpu-port", "18005", "--max-new-tokens", "512"]
    print(
        json.dumps({"profiles": PROFILES, "pilot_records": 5, "full_dataset_after_pilots": True}),
        flush=True,
    )
    if not args.execute:
        print("PLAN ONLY: no servers started or output written.")
        return
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    if export["source_files"] != model_inventory(args.model_dir.resolve()):
        raise ValueError("Source changed since export")
    dataset_sha = digest(args.dataset_file)
    reports = []

    def run(name, options, pilot):
        folder = args.output_dir / name
        command = common + options + ["--output-dir", str(folder.resolve()), "--execute"]
        if pilot:
            command += ["--limit", "5"]
        if args.resume and (folder / "summary.json").exists():
            previous = json.loads((folder / "run.json").read_text())
            defaults = dict(
                llama_server=args.llama_server,
                cpu_port=18005,
                threads=16,
                batch_threads=16,
                context=8192,
                numa_node=None,
                cpu_cores=None,
                load_mode="auto",
            )
            for key, value in zip(options[::2], options[1::2], strict=True):
                field = key[2:].replace("-", "_")
                defaults[field] = (
                    int(value) if field in {"threads", "batch_threads", "numa_node"} else value
                )
            expected = server_command(
                SimpleNamespace(**defaults), args.gguf_dir.resolve() / "student-f16.gguf"
            )
            if (
                previous["command"] != expected
                or previous["dataset_sha256"] != dataset_sha
                or previous["gguf_sha256"] != export["gguf_sha256"]
                or previous["source_files"] != export["source_files"]
                or previous["max_new_tokens"] != 512
            ):
                raise ValueError(f"{name}: resume configuration/provenance mismatch")
            print(f"Reusing completed {name}", flush=True)
        else:
            print(f"Starting {name}; log={args.output_dir / (name + '.log')}", flush=True)
            with (args.output_dir / (name + ".log")).open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode not in {0, 2}:
                raise RuntimeError(f"{name} failed: exit {result.returncode}; inspect its log")
        summary = json.loads((folder / "summary.json").read_text())
        if (
            not summary.get("complete")
            or not summary.get("source_files_unchanged")
            or summary.get("gpu_processes_unchanged") is False
        ):
            raise RuntimeError(f"{name}: incomplete or changing reference; comparison rejected")
        record = {
            "name": name,
            "options": options,
            "records": summary["total"],
            "mean_ms": summary["backends"]["cpu"]["latency"]["mean_ms"],
            "no_regression_gate": summary["no_regression_gate"],
            "field_regressions": summary["field_regressions"],
            "cpu_native_timings": summary["cpu_native_timings"],
        }
        print(json.dumps(record), flush=True)
        return record

    for name, options in PROFILES:
        reports.append(run(name, options, True))
        (args.output_dir / "pilots.json").write_text(json.dumps(reports, indent=2) + "\n")
    selected, pilot_passed = choose_profile(reports)
    selection = {
        "selected": selected["name"],
        "pilot_quality_passed": pilot_passed,
        "purpose": "confirmation" if pilot_passed else "diagnostic only; do not deploy",
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection), flush=True)
    full = run("full-41", selected["options"], False)
    (args.output_dir / "result.json").write_text(
        json.dumps({**selection, "full": full}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
