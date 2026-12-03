"""Compare unquantized CPU GGUF with GPU on the same frozen real test set.

Starts only a private disposable CPU llama-server. Does not change production APIs.
Reports contain private real inputs/outputs and stay in ignored output directories.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from app.schemas.student_extraction import STUDENT_SCHEMA_VERSION, validate_student_target
from app.services.student_model_runtime import (
    apply_student_chat_template,
    parse_student_json_output,
)
from tools.export_student_gguf import model_inventory
from tools.ocr_benchmark_bundle import digest
from tools.ocr_benchmark_metrics import latency
from tools.quantize_student_gguf import SUPPORTED_QUANT_TYPES


def post(url, payload, timeout=600):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def gpu_process_snapshot(url):
    """Use Linux listener/engine process identity, never ModelCard.created.

    vLLM constructs response model cards on demand; their timestamps are not
    process/model load timestamps. Never record whole process arguments/secrets.
    """
    parsed = urlparse(url)
    if parsed.hostname not in {"127.0.0.1", "localhost"} or not Path("/proc/stat").exists():
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    listeners = subprocess.run(["ss", "-lntpH"], capture_output=True, text=True, check=True).stdout
    pid = None
    for line in listeners.splitlines():
        columns = line.split()
        if len(columns) > 4 and columns[3].endswith(f":{port}"):
            match = re.search(r"pid=(\d+)", line)
            if match:
                pid = int(match.group(1))
                break
    if pid is None:
        return None
    btime = next(
        int(line.split()[1])
        for line in Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime ")
    )
    todo, records = [pid], []
    while todo:
        current = todo.pop()
        base = Path(f"/proc/{current}")
        try:
            fields = (base / "stat").read_text().rpartition(")")[2].split()
            ticks = int(fields[19])
            item = {
                "pid": current,
                "start_ticks": ticks,
                "started_unix": btime + ticks / os.sysconf("SC_CLK_TCK"),
                "name": (base / "comm").read_text().strip(),
            }
            args = (base / "cmdline").read_bytes().decode().split("\0")
            if "--dtype" in args:
                item["dtype"] = args[args.index("--dtype") + 1]
            records.append(item)
            todo.extend(int(x) for x in (base / f"task/{current}/children").read_text().split())
        except FileNotFoundError:
            continue
    return sorted(records, key=lambda x: x["pid"])


def flatten(value, prefix="$"):
    result = {}
    if isinstance(value, dict):
        for key in sorted(value):
            result.update(flatten(value[key], f"{prefix}.{key}"))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            result.update(flatten(item, f"{prefix}[{i}]"))
    else:
        result[prefix] = value
    return result


def freeze_records(path, tokenizer, context, maximum):
    result, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("schema_version") != STUDENT_SCHEMA_VERSION
            or row.get("id") in seen
            or not row.get("id")
        ):
            raise ValueError("Wrong student schema or missing/duplicate dataset ID")
        seen.add(row["id"])
        messages = row.get("messages", [])
        if len(messages) != 2 or [m.get("role") for m in messages] != ["user", "assistant"]:
            raise ValueError("Expected the existing user/assistant evaluation records")
        expected = json.loads(messages[1]["content"])
        validate_student_target(expected)
        prompt = apply_student_chat_template(
            tokenizer, messages[:1], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) + maximum > context:
            raise ValueError(f"Context would truncate record {row['id']}")
        result.append({"id": row["id"], "expected": expected, "prompt": prompt, "prompt_ids": ids})
    if not result:
        raise ValueError("Empty real test dataset")
    return result


def score(raw, expected, stopped):
    result = {
        "raw_output": raw,
        "prediction": None,
        "json_valid": False,
        "schema_valid": False,
        "truncated": not stopped,
    }
    try:
        value = parse_student_json_output(raw)
        result.update(json_valid=True, prediction=value)
        validate_student_target(value)
        result["schema_valid"] = stopped
    except (TypeError, ValueError) as exc:
        result["error"] = str(exc)
    ef, pf = flatten(expected), flatten(result["prediction"]) if result["schema_valid"] else {}
    correct = [k for k, v in ef.items() if k in pf and pf[k] == v]
    result.update(
        expected_fields=len(ef),
        predicted_fields=len(pf),
        correct_fields=len(correct),
        correct_paths=correct,
        exact=result["schema_valid"] and result["prediction"] == expected,
        applicant_count_match=result["schema_valid"]
        and len(result["prediction"]["a"]) == len(expected["a"]),
    )
    return result


def paired_diff(gpu, cpu, expected):
    gf = flatten(gpu["prediction"]) if gpu["schema_valid"] else {}
    cf = flatten(cpu["prediction"]) if cpu["schema_valid"] else {}
    ef = flatten(expected)
    changes = []
    for key in sorted(set(gf) | set(cf)):
        if (key in gf) == (key in cf) and gf.get(key) == cf.get(key):
            continue
        changes.append(
            {
                "path": key,
                "gpu_present": key in gf,
                "cpu_present": key in cf,
                "gpu": gf.get(key),
                "cpu": cf.get(key),
                "expected_present": key in ef,
                "expected": ef.get(key),
                "regression": key in ef
                and key in gf
                and gf[key] == ef[key]
                and (key not in cf or cf[key] != ef[key]),
                "improvement": key in ef
                and key in cf
                and cf[key] == ef[key]
                and (key not in gf or gf[key] != ef[key]),
            }
        )
    return {
        "semantic_equal": gpu["schema_valid"]
        and cpu["schema_valid"]
        and gpu["prediction"] == cpu["prediction"],
        "new_invalid": gpu["schema_valid"] and not cpu["schema_valid"],
        "applicant_count_regression": gpu["applicant_count_match"]
        and not cpu["applicant_count_match"],
        "changes": changes,
    }


def field_alias(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def summarize_field_breakdown(rows: list[dict], backend: str) -> dict[str, dict]:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        expected = flatten(row["expected"]) if "expected" in row else {}
        pred_obj = row[backend]["prediction"] if row[backend]["schema_valid"] else {}
        predicted = flatten(pred_obj) if pred_obj else {}
        for key in set(expected) | set(predicted):
            alias = field_alias(key)
            bucket = counts.setdefault(alias, {"expected": 0, "predicted": 0, "correct": 0})
            if key in expected:
                bucket["expected"] += 1
            if key in predicted:
                bucket["predicted"] += 1
            if key in expected and key in predicted and predicted[key] == expected[key]:
                bucket["correct"] += 1
    breakdown: dict[str, dict] = {}
    for alias in sorted(counts):
        item = counts[alias]
        denom = item["expected"] + item["predicted"]
        breakdown[alias] = {
            **item,
            "f1": (2 * item["correct"] / denom) if denom else 0.0,
        }
    return breakdown


def _summarize_backend(values: list[dict]) -> dict:
    correct = sum(v["correct_fields"] for v in values)
    expected = sum(v["expected_fields"] for v in values)
    predicted = sum(v["predicted_fields"] for v in values)
    return {
        "json_valid": sum(v["json_valid"] for v in values),
        "schema_valid": sum(v["schema_valid"] for v in values),
        "exact_matches": sum(v["exact"] for v in values),
        "applicant_count_matches": sum(v["applicant_count_match"] for v in values),
        "correct_fields": correct,
        "expected_fields": expected,
        "predicted_fields": predicted,
        "field_f1": 2 * correct / (expected + predicted) if expected + predicted else 0,
        "latency": latency([v["elapsed_ms"] for v in values]),
        "generated_tokens": sum(v["generated_tokens"] for v in values),
    }


def _summarize_diff_group(rows: list[dict], diff_key: str) -> dict:
    regressions = [
        dict(id=r["id"], **c) for r in rows for c in r[diff_key]["changes"] if c["regression"]
    ]
    improvements = [
        dict(id=r["id"], **c) for r in rows for c in r[diff_key]["changes"] if c["improvement"]
    ]
    all_changes = [
        dict(id=r["id"], **c) for r in rows for c in r[diff_key]["changes"]
    ]
    passed = not regressions and all(
        not r[diff_key]["new_invalid"] and not r[diff_key]["applicant_count_regression"]
        for r in rows
    )
    passed = passed and all(r["cpu"]["schema_valid"] for r in rows)
    return {
        "identical_json": sum(r[diff_key]["semantic_equal"] for r in rows),
        "changed_json": sum(not r[diff_key]["semantic_equal"] for r in rows),
        "field_regressions": len(regressions),
        "regressions": regressions,
        "regression_fields": sorted({field_alias(c["path"]) for c in regressions}),
        "field_improvements": len(improvements),
        "improvements": improvements,
        "improvement_fields": sorted({field_alias(c["path"]) for c in improvements}),
        "total_field_changes": len(all_changes),
        "no_regression_gate": "PASS_ON_TEST_SET" if passed else "FAIL_DO_NOT_DEPLOY",
    }


def summarize(rows):
    summary = {"total": len(rows), "backends": {}}
    backends = ["gpu", "cpu"]
    has_baseline = bool(rows) and all("baseline" in r and "diff_vs_baseline" in r for r in rows)
    if has_baseline:
        backends.append("baseline")
    for backend in backends:
        summary["backends"][backend] = _summarize_backend([r[backend] for r in rows])
    gpu_diff = _summarize_diff_group(rows, "diff")
    summary.update(
        identical_json=gpu_diff["identical_json"],
        changed_json=gpu_diff["changed_json"],
        field_regressions=gpu_diff["field_regressions"],
        regressions=gpu_diff["regressions"],
        field_improvements=gpu_diff["field_improvements"],
        no_regression_gate=gpu_diff["no_regression_gate"],
    )
    if rows and all("expected" in r for r in rows):
        summary["field_breakdown"] = {
            backend: summarize_field_breakdown(rows, backend) for backend in backends
        }
    if has_baseline:
        summary["vs_baseline"] = _summarize_diff_group(rows, "diff_vs_baseline")
    return summary


def validate_gguf_export(
    export: dict, gguf_dir: Path, *, allow_quantized: bool = False
) -> tuple[str, Path]:
    precision = export.get("output_type")
    types = set(export.get("tensor_types", {}))
    quantization = export.get("quantization", "none")
    if precision in {"F32", "F16"}:
        allowed = {"F32"} if precision == "F32" else {"F16", "F32"}
        if quantization != "none" or not types <= allowed or precision not in types:
            raise ValueError("Only unquantized F32/F16 GGUF is allowed")
    elif allow_quantized and precision in SUPPORTED_QUANT_TYPES:
        allowed = {precision, "F16", "F32"}
        if quantization != precision or not types <= allowed or precision not in types:
            raise ValueError(f"Invalid quantized {precision} GGUF metadata: {types}")
        if not export.get("source_f16_sha256"):
            raise ValueError("Quantized GGUF export must record verified source_f16_sha256 provenance")
    else:
        raise ValueError(
            "Only unquantized F32/F16 GGUF is allowed (pass --allow-quantized for Q8_0 trials)"
        )
    filename = export.get("gguf_filename", f"student-{precision.lower()}.gguf")
    gguf = gguf_dir / filename
    if digest(gguf) != export["gguf_sha256"]:
        raise ValueError("GGUF checksum mismatch")
    return precision, gguf


def process_memory_snapshot(pid: int) -> dict | None:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return None
    try:
        text = status_path.read_text(encoding="utf-8")
    except OSError:
        return None
    metrics: dict[str, int] = {}
    for line in text.splitlines():
        if line.startswith(("VmHWM:", "VmRSS:")):
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                metrics[key] = int(parts[0])
    if not metrics:
        return None
    result: dict[str, int | float] = {"pid": pid}
    if "VmHWM" in metrics:
        result["vm_hwm_kb"] = metrics["VmHWM"]
        result["vm_hwm_mib"] = round(metrics["VmHWM"] / 1024, 2)
    if "VmRSS" in metrics:
        result["rss_kb"] = metrics["VmRSS"]
        result["rss_mib"] = round(metrics["VmRSS"] / 1024, 2)
    return result


def load_baseline_records(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec_id = row.get("id")
        if not rec_id or "cpu" not in row:
            raise ValueError(f"Invalid baseline record in {path}")
        records[rec_id] = row
    if not records:
        raise ValueError(f"Empty baseline records file: {path}")
    return records


def placement_prefix(node, cores):
    if node is None and cores is None:
        return []
    if (
        node is None
        or node < 0
        or not cores
        or not re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", cores)
    ):
        raise ValueError("NUMA placement requires nonnegative --numa-node and numeric --cpu-cores")
    executable = shutil.which("numactl")
    if not executable:
        raise ValueError("Install numactl for explicit CPU and memory placement")
    return [executable, f"--physcpubind={cores}", f"--membind={node}"]


def common_prefix_ids(rows: list[dict]) -> list[int]:
    if len(rows) < 2:
        return []
    first = rows[0]["prompt_ids"]
    limit = min(len(row["prompt_ids"]) for row in rows)
    end = 0
    while end < limit and all(row["prompt_ids"][end] == first[end] for row in rows[1:]):
        end += 1
    return list(first[:end])


def server_command(args, gguf):
    prefix = placement_prefix(args.numa_node, args.cpu_cores)
    if prefix and args.load_mode != "none":
        raise ValueError("NUMA trials require --load-mode none for private local weight allocation")
    kv_type = getattr(args, "kv_type", "f32")
    flash_attn = getattr(args, "flash_attn", "off")
    spec_type = getattr(args, "spec_type", "none")
    spec_ngram_n = getattr(args, "spec_ngram_n", None)
    spec_ngram_m = getattr(args, "spec_ngram_m", None)
    cmd = prefix + [
        str(args.llama_server.resolve()),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.cpu_port),
        "-ngl",
        "0",
        "-t",
        str(args.threads),
        "-tb",
        str(args.batch_threads),
        "-c",
        str(args.context),
        "--parallel",
        "1",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "--flash-attn",
        flash_attn,
        "--no-context-shift",
        "--offline",
        "--no-webui",
        "--load-mode",
        args.load_mode,
    ]
    if spec_type and spec_type != "none":
        cmd += ["--spec-type", spec_type]
        if spec_type == "ngram-mod":
            if spec_ngram_n is not None:
                cmd += ["--spec-ngram-mod-n-match", str(spec_ngram_n)]
            if spec_ngram_m is not None:
                cmd += ["--spec-ngram-mod-n-max", str(spec_ngram_m)]
        elif spec_type in {"ngram-simple", "ngram-map-k", "ngram-map-k4v"}:
            if spec_ngram_n is not None:
                cmd += [f"--spec-{spec_type}-size-n", str(spec_ngram_n)]
            if spec_ngram_m is not None:
                cmd += [f"--spec-{spec_type}-size-m", str(spec_ngram_m)]
    draft_model = getattr(args, "draft_model", None)
    if draft_model is not None:
        if not spec_type or spec_type == "none":
            cmd += ["--spec-type", "draft-simple"]
        draft_kv = getattr(args, "draft_kv_type", None) or kv_type
        cmd += [
            "--spec-draft-model",
            str(Path(draft_model).resolve()),
            "--spec-draft-ngl",
            "0",
            "--spec-draft-type-k",
            draft_kv,
            "--spec-draft-type-v",
            draft_kv,
        ]
        if getattr(args, "draft_n_max", None) is not None:
            cmd += ["--spec-draft-n-max", str(args.draft_n_max)]
        if getattr(args, "draft_n_min", None) is not None:
            cmd += ["--spec-draft-n-min", str(args.draft_n_min)]
        if getattr(args, "draft_p_min", None) is not None:
            cmd += ["--spec-draft-p-min", str(args.draft_p_min)]
        if getattr(args, "draft_threads", None) is not None:
            cmd += ["--spec-draft-threads", str(args.draft_threads)]
        if getattr(args, "draft_batch_threads", None) is not None:
            cmd += ["--spec-draft-threads-batch", str(args.draft_batch_threads)]
    return cmd


def ensure_private_port(port):
    with socket.socket() as sock:
        # Sequential trials can leave TIME_WAIT sockets after the owned server exits.
        # A live listener must still fail this check.
        option = socket.SO_EXCLUSIVEADDRUSE if os.name == "nt" else socket.SO_REUSEADDR
        sock.setsockopt(socket.SOL_SOCKET, option, 1)
        sock.bind(("127.0.0.1", port))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-file", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gguf-dir", type=Path, required=True)
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--gpu-project-root", type=Path, required=True)
    parser.add_argument("--gpu-url", default="http://127.0.0.1:8005")
    parser.add_argument("--gpu-model", default="student-extractor")
    parser.add_argument("--cpu-port", type=int, default=18005)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch-threads", type=int, default=16)
    parser.add_argument("--numa-node", type=int)
    parser.add_argument("--cpu-cores")
    parser.add_argument("--load-mode", choices=["auto", "none"], default="auto")
    parser.add_argument("--kv-type", choices=["f32", "f16", "q8_0"], default="f32")
    parser.add_argument("--flash-attn", choices=["off", "on", "auto"], default="off")
    parser.add_argument("--cache-prompt", action="store_true")
    parser.add_argument(
        "--spec-type",
        choices=[
            "none",
            "draft-simple",
            "ngram-simple",
            "ngram-map-k",
            "ngram-map-k4v",
            "ngram-mod",
        ],
        default="none",
    )
    parser.add_argument("--spec-ngram-n", type=int)
    parser.add_argument("--spec-ngram-m", type=int)
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--draft-n-max", type=int)
    parser.add_argument("--draft-n-min", type=int)
    parser.add_argument("--draft-p-min", type=float)
    parser.add_argument("--draft-threads", type=int)
    parser.add_argument("--draft-batch-threads", type=int)
    parser.add_argument("--draft-kv-type", choices=["f32", "f16", "q8_0"])
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-quantized", action="store_true")
    parser.add_argument("--baseline-records", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not (
        1 <= args.threads <= 128 and 1 <= args.batch_threads <= 128 and 1 <= args.cpu_port <= 65535
    ):
        parser.error("Invalid thread budget/port")
    if not args.llama_server.is_file():
        parser.error("Local CPU llama-server binary is required")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    model = args.model_dir.resolve()
    gguf_dir = args.gguf_dir.resolve()
    output = args.output_dir.resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in [model, gguf_dir]):
        parser.error("Reports must be separate from source model and GGUF artifacts")
    export = json.loads((gguf_dir / "export.json").read_text())
    try:
        precision, gguf = validate_gguf_export(
            export, gguf_dir, allow_quantized=args.allow_quantized
        )
    except ValueError as exc:
        parser.error(str(exc))
    if export["source_files"] != model_inventory(model):
        parser.error("Source model differs from GGUF export provenance")
    baseline_map = None
    if args.baseline_records is not None:
        if not args.baseline_records.is_file():
            parser.error(f"Baseline records file not found: {args.baseline_records}")
        baseline_map = load_baseline_records(args.baseline_records.resolve())
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    rows = freeze_records(args.dataset_file, tokenizer, args.context, args.max_new_tokens)
    if args.limit:
        rows = rows[: args.limit]
    if baseline_map is not None:
        for row in rows:
            if row["id"] not in baseline_map:
                parser.error(f"Baseline records missing dataset id {row['id']}")
            if (
                "expected" in baseline_map[row["id"]]
                and baseline_map[row["id"]]["expected"] != row["expected"]
            ):
                parser.error(f"Baseline expected target mismatch for id {row['id']}")
    try:
        command = server_command(args, gguf)
    except ValueError as exc:
        parser.error(str(exc))
    print(
        json.dumps({"execute": args.execute, "records": len(rows), "command": command}), flush=True
    )
    if not args.execute:
        return
    prefix = placement_prefix(args.numa_node, args.cpu_cores)
    if prefix:
        subprocess.run(prefix + ["/usr/bin/true"], check=True)
    ensure_private_port(args.cpu_port)
    with urllib.request.urlopen(args.gpu_url + "/v1/models", timeout=10) as f:
        models = json.load(f)
    served = next(m for m in models["data"] if m["id"] == args.gpu_model)
    gpu_path = Path(served["root"])
    if not gpu_path.is_absolute():
        gpu_path = args.gpu_project_root / gpu_path
    if gpu_path.resolve() != model:
        raise ValueError("GPU API points to another model directory")
    gpu_before = gpu_process_snapshot(args.gpu_url)
    if gpu_before and any(
        (model / f["path"]).stat().st_mtime > min(x["started_unix"] for x in gpu_before)
        for f in export["source_files"]
    ):
        raise ValueError(
            "Source files changed after GPU server loaded; cannot certify the same snapshot"
        )
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "frozen_inputs.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    prefix_ids = common_prefix_ids(rows) if args.cache_prompt else []
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "dataset_sha256": digest(args.dataset_file),
        "gguf_sha256": export["gguf_sha256"],
        "llama_commit": export["llama_commit"],
        "output_type": precision,
        "quantization": export.get("quantization", "none"),
        "source_f16_sha256": export.get("source_f16_sha256"),
        "baseline_records": str(args.baseline_records.resolve())
        if args.baseline_records is not None
        else None,
        "threads": args.threads,
        "batch_threads": args.batch_threads,
        "numa_node": args.numa_node,
        "cpu_cores": args.cpu_cores,
        "load_mode": args.load_mode,
        "kv_type": args.kv_type,
        "flash_attn": args.flash_attn,
        "spec_type": args.spec_type,
        "spec_ngram_n": args.spec_ngram_n,
        "spec_ngram_m": args.spec_ngram_m,
        "draft_model": str(args.draft_model.resolve()) if args.draft_model is not None else None,
        "draft_n_max": args.draft_n_max,
        "draft_n_min": args.draft_n_min,
        "draft_p_min": args.draft_p_min,
        "draft_threads": args.draft_threads,
        "draft_batch_threads": args.draft_batch_threads,
        "draft_kv_type": args.draft_kv_type,
        "command": command,
        "gpu_model": served,
        "source_files": export["source_files"],
        "cpu_cache_prompt": bool(args.cache_prompt),
        "warmed_prefix_tokens": len(prefix_ids),
        "gpu_cache_isolation": "unique cache_salt per completion",
        "max_new_tokens": args.max_new_tokens,
        "gpu_processes_before": gpu_before,
    }
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS="1",
    )
    log = (args.output_dir / "llama-server.log").open("w")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    cpu_url = f"http://127.0.0.1:{args.cpu_port}"
    results = []
    cpu_memory = None
    try:
        deadline = time.monotonic() + 240
        while True:
            if process.poll() is not None:
                raise RuntimeError("CPU server exited; inspect llama-server.log")
            try:
                with urllib.request.urlopen(cpu_url + "/health", timeout=2) as f:
                    if f.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("CPU server startup timed out")
            time.sleep(0.5)
        # Verify text tokenization independently, then submit the same IDs to both runtimes.
        for row in rows:
            actual = post(
                cpu_url + "/tokenize",
                {"content": row["prompt"], "add_special": False, "parse_special": True},
            )["tokens"]
            if actual != row["prompt_ids"]:
                raise ValueError(f"GGUF/HF token IDs differ for {row['id']}")
        print(json.dumps({"tokenizer_parity": True, "records": len(rows)}), flush=True)
        # Warm up cleanly: when cache_prompt is enabled, warm only the shared
        # static instruction prefix so record 0 gets no document-text cache hit.
        warmup_prompt = prefix_ids if (args.cache_prompt and prefix_ids) else rows[0]["prompt_ids"]
        post(
            cpu_url + "/completion",
            {
                "prompt": warmup_prompt,
                "n_predict": 1,
                "temperature": 0,
                "cache_prompt": bool(args.cache_prompt),
            },
        )
        post(
            args.gpu_url + "/v1/completions",
            {
                "model": args.gpu_model,
                "prompt": rows[0]["prompt_ids"],
                "max_tokens": 1,
                "temperature": 0,
                "cache_salt": str(uuid.uuid4()),
            },
        )
        stop = [
            x
            for x in ["<|im_end|>", "<|endoftext|>", "<end_of_turn>"]
            if x in tokenizer.get_vocab()
        ]
        with (args.output_dir / "records.jsonl").open("w", encoding="utf-8") as output:
            for index, row in enumerate(rows):
                started = time.perf_counter()
                g = post(
                    args.gpu_url + "/v1/completions",
                    {
                        "model": args.gpu_model,
                        "prompt": row["prompt_ids"],
                        "temperature": 0,
                        "max_tokens": args.max_new_tokens,
                        "stop": stop,
                        "seed": 42,
                        "cache_salt": str(uuid.uuid4()),
                    },
                )
                elapsed = (time.perf_counter() - started) * 1000
                gpu = score(
                    g["choices"][0]["text"],
                    row["expected"],
                    g["choices"][0]["finish_reason"] == "stop",
                )
                gpu.update(
                    elapsed_ms=elapsed,
                    generated_tokens=g["usage"]["completion_tokens"],
                    usage=g["usage"],
                )
                if g["usage"]["prompt_tokens"] != len(row["prompt_ids"]):
                    raise ValueError("GPU prompt token count mismatch")
                started = time.perf_counter()
                c = post(
                    cpu_url + "/completion",
                    {
                        "prompt": row["prompt_ids"],
                        "n_predict": args.max_new_tokens,
                        "temperature": 0,
                        "samplers": ["temperature"],
                        "repeat_penalty": 1,
                        "presence_penalty": 0,
                        "frequency_penalty": 0,
                        "stop": stop,
                        "seed": 42,
                        "cache_prompt": bool(args.cache_prompt),
                        "return_tokens": True,
                    },
                )
                elapsed = (time.perf_counter() - started) * 1000
                cpu = score(
                    c["content"],
                    row["expected"],
                    c.get("stop_type") in ["eos", "word"] and not c.get("truncated", False),
                )
                cpu.update(
                    elapsed_ms=elapsed,
                    generated_tokens=c["tokens_predicted"],
                    timings=c.get("timings"),
                    stop_type=c.get("stop_type"),
                    tokens=c.get("tokens"),
                )
                item = {
                    "id": row["id"],
                    "gpu": gpu,
                    "cpu": cpu,
                    "expected": row["expected"],
                    "diff": paired_diff(gpu, cpu, row["expected"]),
                }
                if baseline_map is not None:
                    base_cpu = baseline_map[row["id"]]["cpu"]
                    item["baseline"] = base_cpu
                    item["diff_vs_baseline"] = paired_diff(base_cpu, cpu, row["expected"])
                results.append(item)
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
                output.flush()
                summary = summarize(results)
                (args.output_dir / "summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                if len(results) == 5:
                    (args.output_dir / "first_5_summary.json").write_text(
                        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                progress = {
                    "completed": index + 1,
                    "total": len(rows),
                    "id": row["id"],
                    "gpu_ms": gpu["elapsed_ms"],
                    "cpu_ms": cpu["elapsed_ms"],
                    "same_json": item["diff"]["semantic_equal"],
                    "regressions": sum(x["regression"] for x in item["diff"]["changes"]),
                }
                if baseline_map is not None:
                    progress["same_as_baseline"] = item["diff_vs_baseline"]["semantic_equal"]
                    progress["regressions_vs_baseline"] = sum(
                        x["regression"] for x in item["diff_vs_baseline"]["changes"]
                    )
                print(json.dumps(progress), flush=True)
        cpu_memory = process_memory_snapshot(process.pid)
    finally:
        if cpu_memory is None and process.poll() is None:
            cpu_memory = process_memory_snapshot(process.pid)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        log.close()
    if len(results) != len(rows):
        raise RuntimeError("Benchmark incomplete")
    summary = summarize(results)
    summary["complete"] = True
    summary["output_type"] = precision
    summary["quantization"] = export.get("quantization", "none")
    summary["source_files_unchanged"] = export["source_files"] == model_inventory(model)
    summary["gpu_processes_unchanged"] = (
        (gpu_before == gpu_process_snapshot(args.gpu_url)) if gpu_before else None
    )
    if cpu_memory is not None:
        summary["cpu_memory"] = cpu_memory
    timings = [r["cpu"]["timings"] for r in results]
    prompt_ms_values = [t["prompt_ms"] for t in timings]
    gen_ms_values = [t["predicted_ms"] for t in timings]
    summary["cpu_native_timings"] = {
        "mean_prompt_ms": sum(prompt_ms_values) / len(prompt_ms_values),
        "mean_generation_ms": sum(gen_ms_values) / len(gen_ms_values),
        "mean_prompt_n": sum(t.get("prompt_n", 0) for t in timings) / len(timings),
        "mean_cache_n": sum(t.get("cache_n", 0) for t in timings) / len(timings),
        "mean_prompt_tokens_per_second": sum(t.get("prompt_per_second", 0.0) for t in timings)
        / len(timings),
        "mean_generation_tokens_per_second": sum(t["predicted_per_second"] for t in timings)
        / len(timings),
        "prompt_latency": latency(prompt_ms_values),
        "generation_latency": latency(gen_ms_values),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary["source_files_unchanged"] or summary["gpu_processes_unchanged"] is False:
        raise RuntimeError("Reference/source changed during benchmark; do not use the comparison")
    if summary["no_regression_gate"] != "PASS_ON_TEST_SET":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
