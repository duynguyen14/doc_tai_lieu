"""Quantize a verified unquantized F16 student GGUF to Q8_0 without modifying F16."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

from tools.ocr_benchmark_bundle import digest

SUPPORTED_QUANT_TYPES = ("Q8_0",)


def inspect_quantized(path: Path, llama_dir: Path, quant_type: str) -> dict:
    quant = quant_type.upper()
    if quant not in SUPPORTED_QUANT_TYPES:
        raise ValueError(f"Unsupported quantization type: {quant_type}")
    gguf_py = str(llama_dir / "gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    gguf = importlib.import_module("gguf")
    reader = gguf.GGUFReader(str(path))
    types: dict[str, int] = {}
    for tensor in reader.tensors:
        name = tensor.tensor_type.name
        types[name] = types.get(name, 0) + 1
    allowed = {quant, "F16", "F32"}
    if not reader.tensors or not set(types) <= allowed or quant not in types:
        raise ValueError(f"Expected quantized {quant} tensors (with F16/F32 norms); found {types}")
    return {
        "tensor_types": types,
        "tensors": len(reader.tensors),
        "parameters": sum(int(t.n_elements) for t in reader.tensors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f16-dir", type=Path, required=True)
    parser.add_argument("--llama-dir", type=Path, required=True)
    parser.add_argument("--llama-quantize", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quant-type", choices=list(SUPPORTED_QUANT_TYPES), default="Q8_0")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.threads <= 128:
        parser.error("Invalid thread count")

    f16_dir = args.f16_dir.resolve()
    llama = args.llama_dir.resolve()
    quantizer = args.llama_quantize.resolve()
    target = args.output_dir.resolve()

    if target.exists() or any(
        target.is_relative_to(p) or p.is_relative_to(target) for p in [f16_dir, llama]
    ):
        parser.error("Choose a new output directory separate from F16 export and llama.cpp source")
    if not quantizer.is_file():
        parser.error("Local CPU llama-quantize binary is required")
    export_meta_path = f16_dir / "export.json"
    if not export_meta_path.is_file():
        parser.error("Verified F16 export.json is required")

    f16_export = json.loads(export_meta_path.read_text(encoding="utf-8"))
    if f16_export.get("output_type") != "F16" or f16_export.get("quantization") != "none":
        parser.error("Quantization source must be a verified unquantized F16 GGUF export")
    f16_filename = f16_export.get("gguf_filename", "student-f16.gguf")
    f16_gguf = f16_dir / f16_filename
    if not f16_gguf.is_file():
        parser.error(f"Missing verified F16 GGUF: {f16_gguf}")
    f16_sha_before = digest(f16_gguf)
    if f16_sha_before != f16_export.get("gguf_sha256"):
        parser.error("Source F16 GGUF checksum does not match export.json")

    commit = subprocess.check_output(
        ["git", "-C", str(llama), "rev-parse", "HEAD"], text=True
    ).strip()
    quant = args.quant_type.upper()
    filename = f"student-{quant.lower()}.gguf"
    output_gguf = target / filename
    command = [
        str(quantizer),
        str(f16_gguf),
        str(output_gguf),
        quant,
        str(args.threads),
    ]
    metadata = {
        "source_dir": f16_export["source_dir"],
        "source_files": f16_export["source_files"],
        "source_config_dtype": f16_export.get("source_config_dtype"),
        "source_tensor_types": f16_export.get("source_tensor_types"),
        "source_f16_dir": str(f16_dir),
        "source_f16_gguf": str(f16_gguf),
        "source_f16_sha256": f16_sha_before,
        "llama_commit": commit,
        "command": command,
        "quantization": quant,
        "output_type": quant,
        "gguf_filename": filename,
        "threads": args.threads,
    }
    print(json.dumps({"execute": args.execute, **metadata}, indent=2), flush=True)
    if not args.execute:
        print("PLAN ONLY: no files written or quantization started.")
        return

    target.mkdir(parents=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS=str(args.threads),
    )
    with (target / "quantize.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"Quantization failed ({result.returncode}); inspect {target / 'quantize.log'}")

    inspected = inspect_quantized(output_gguf, llama, quant)
    expected_params = f16_export.get("parameters")
    if expected_params is not None and inspected["parameters"] != expected_params:
        raise RuntimeError(
            f"Quantized parameter count ({inspected['parameters']}) differs from F16 ({expected_params})"
        )
    if digest(f16_gguf) != f16_sha_before:
        raise RuntimeError("Source F16 GGUF changed during quantization")

    metadata.update(inspected)
    metadata.update(gguf_sha256=digest(output_gguf), gguf_size=output_gguf.stat().st_size)
    (target / "export.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: metadata[k]
                for k in [
                    "quantization",
                    "output_type",
                    "tensor_types",
                    "parameters",
                    "gguf_size",
                    "gguf_sha256",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
