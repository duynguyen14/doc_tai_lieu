"""Export existing merged Qwen3 weights to GGUF F32; no quantization/download."""

from __future__ import annotations

import argparse
import importlib
import json
import os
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


def inspect_f32(path: Path, llama_dir: Path) -> dict:
    sys.path.insert(0, str(llama_dir / "gguf-py"))
    gguf = importlib.import_module("gguf")
    reader = gguf.GGUFReader(str(path))
    types = {}
    for tensor in reader.tensors:
        name = tensor.tensor_type.name
        types[name] = types.get(name, 0) + 1
    if not reader.tensors or set(types) != {"F32"}:
        raise ValueError(f"Expected unquantized F32 tensors exclusively; found {types}")
    return {
        "tensor_types": types,
        "tensors": len(reader.tensors),
        "parameters": sum(int(t.n_elements) for t in reader.tensors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--llama-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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
    command = [
        sys.executable,
        str(converter),
        str(source),
        "--outtype",
        "f32",
        "--outfile",
        str(target / "student-f32.gguf"),
    ]
    metadata = {
        "source_dir": str(source),
        "source_files": files,
        "llama_commit": commit,
        "source_config_dtype": config.get("dtype", config.get("torch_dtype")),
        "command": command,
        "quantization": "none",
        "output_type": "F32",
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
        raise RuntimeError(f"F32 export failed ({r.returncode}); inspect {target / 'convert.log'}")
    output = target / "student-f32.gguf"
    metadata.update(inspect_f32(output, llama))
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
