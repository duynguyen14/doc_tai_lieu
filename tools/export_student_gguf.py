"""Export merged Qwen3 weights to GGUF F32/F16; no quantization/download."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

from tools.ocr_benchmark_bundle import digest


def model_inventory(source: Path) -> list[dict]:
    names = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "chat_template.json",
        "tokenizer.model",
    }
    paths = [
        p
        for p in source.iterdir()
        if p.is_file()
        and (p.name in names or p.name.endswith((".safetensors", ".safetensors.index.json")))
    ]
    return [{"path": p.name, "size": p.stat().st_size, "sha256": digest(p)} for p in sorted(paths)]


def source_tensor_types(source: Path) -> dict:
    """Read safetensors headers only, without allocating tensor data."""
    types = {}
    for path in sorted(source.glob("*.safetensors")):
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > 100_000_000:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(stream.read(length))
        for name, item in header.items():
            if name != "__metadata__":
                dtype = item["dtype"]
                types[dtype] = types.get(dtype, 0) + 1
    if not types:
        raise ValueError("No source tensors")
    return types


def inspect_float(path: Path, llama_dir: Path, outtype: str) -> dict:
    sys.path.insert(0, str(llama_dir / "gguf-py"))
    gguf = importlib.import_module("gguf")
    reader = gguf.GGUFReader(str(path))
    types = {}
    for tensor in reader.tensors:
        name = tensor.tensor_type.name
        types[name] = types.get(name, 0) + 1
    allowed = {"F32"} if outtype == "f32" else {"F16", "F32"}
    if not reader.tensors or not set(types) <= allowed or outtype.upper() not in types:
        raise ValueError(f"Expected unquantized {outtype.upper()} tensors; found {types}")
    return {
        "tensor_types": types,
        "tensors": len(reader.tensors),
        "parameters": sum(int(t.n_elements) for t in reader.tensors),
    }


def inspect_f32(path: Path, llama_dir: Path) -> dict:
    return inspect_float(path, llama_dir, "f32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--llama-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outtype", choices=["f32", "f16"], default="f32")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source, llama, target = (
        args.model_dir.resolve(),
        args.llama_dir.resolve(),
        args.output_dir.resolve(),
    )
    if target.exists() or any(
        target.is_relative_to(p) or p.is_relative_to(target) for p in [source, llama]
    ):
        parser.error("Choose a new output directory separate from model and llama.cpp source")
    config = json.loads((source / "config.json").read_text())
    if config.get("architectures") != ["Qwen3ForCausalLM"]:
        parser.error("This export is restricted to the existing merged Qwen3ForCausalLM model")
    for name in ["tokenizer.json", "tokenizer_config.json"]:
        if not (source / name).is_file():
            parser.error(f"Missing {name}")
    if not list(source.glob("*.safetensors")):
        parser.error("Merged local safetensors weights are required; no remote model download")
    converter = llama / "convert_hf_to_gguf.py"
    if not converter.is_file():
        parser.error("Existing local llama.cpp checkout is required")
    commit = subprocess.check_output(
        ["git", "-C", str(llama), "rev-parse", "HEAD"], text=True
    ).strip()
    files = model_inventory(source)
    source_types = source_tensor_types(source)
    if args.outtype == "f16" and set(source_types) != {"F16"}:
        parser.error("F16 export requires all source tensors to be F16 to avoid rounding weights")
    filename = f"student-{args.outtype}.gguf"
    command = [
        sys.executable,
        str(converter),
        str(source),
        "--outtype",
        args.outtype,
        "--outfile",
        str(target / filename),
    ]
    metadata = {
        "source_dir": str(source),
        "source_files": files,
        "llama_commit": commit,
        "source_config_dtype": config.get("dtype", config.get("torch_dtype")),
        "command": command,
        "quantization": "none",
        "output_type": args.outtype.upper(),
        "gguf_filename": filename,
        "source_tensor_types": source_types,
    }
    print(json.dumps({"execute": args.execute, **metadata}, indent=2), flush=True)
    if not args.execute:
        print("PLAN ONLY: no models loaded, files written, or download started.")
        return
    target.mkdir(parents=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
    )
    with (target / "convert.log").open("w", encoding="utf-8") as log:
        r = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        raise RuntimeError(f"Export failed ({r.returncode}); inspect {target / 'convert.log'}")
    output = target / filename
    metadata.update(inspect_float(output, llama, args.outtype))
    if files != model_inventory(source):
        raise RuntimeError("Source model changed during conversion")
    metadata.update(gguf_sha256=digest(output), gguf_size=output.stat().st_size)
    (target / "export.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: metadata[k]
                for k in ["output_type", "tensor_types", "parameters", "gguf_size", "gguf_sha256"]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
