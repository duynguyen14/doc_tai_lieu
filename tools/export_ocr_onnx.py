"""Explicit conversion of an existing local Paddle OCR model; no downloads/install."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tools.ocr_benchmark_bundle import digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--execute", action="store_true", help="Default is a read-only conversion plan"
    )
    args = parser.parse_args()
    source, target = args.model_dir.resolve(), args.output_dir.resolve()
    if target.exists() or target.is_relative_to(source) or source.is_relative_to(target):
        parser.error("Choose a new output directory separate from the original model")
    graph = source / (
        "inference.json" if (source / "inference.json").is_file() else "inference.pdmodel"
    )
    for path in [graph, source / "inference.pdiparams", source / "inference.yml"]:
        if not path.is_file():
            parser.error(f"Missing local model file: {path}")
    if not 13 <= args.opset <= 21:
        parser.error("Use a supported opset between 13 and 21")
    files = [
        {"path": p.relative_to(source).as_posix(), "sha256": digest(p)}
        for p in sorted(source.rglob("*"))
        if p.is_file()
    ]
    command = [
        sys.executable,
        "-m",
        "paddle2onnx.command",
        "--model_dir",
        str(source),
        "--model_filename",
        graph.name,
        "--params_filename",
        "inference.pdiparams",
        "--save_file",
        str(target / "inference.onnx"),
        "--opset_version",
        str(args.opset),
        "--optimize_tool",
        "None",
        "--enable_verbose",
        "True",
    ]
    print(json.dumps({"command": command, "execute": args.execute}, indent=2))
    if not args.execute:
        print("PLAN ONLY: no model loaded, files created, conversion or download started.")
        return
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
        POLYGRAPHY_AUTOINSTALL_DEPS="0",
    )
    if importlib.util.find_spec("paddlex") is None or not shutil.which(
        "paddle2onnx", path=env["PATH"]
    ):
        parser.error(
            "Local PaddleX/Paddle2ONNX converter is not installed. "
            "No automatic installation is performed."
        )
    target.mkdir(parents=True, exist_ok=False)
    with (target / "export.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(
            f"ONNX conversion failed ({result.returncode}); see {target / 'export.log'}. "
            "For an incompatible recognizer graph, use export_ocr_checkpoint_onnx."
        )
    shutil.copy2(source / "inference.yml", target / "inference.yml")
    if not (target / "inference.onnx").is_file() or not (target / "inference.yml").is_file():
        raise RuntimeError("Conversion did not produce inference.onnx and inference.yml")
    for item in files:
        if digest(source / item["path"]) != item["sha256"]:
            raise RuntimeError("Source model changed during conversion")
    (target / "conversion.json").write_text(
        json.dumps(
            {
                "source_files": files,
                "opset": args.opset,
                "onnx_sha256": digest(target / "inference.onnx"),
                "note": "Conversion only; accuracy and CPU inference performance "
                "still require benchmarking.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "Local conversion completed. Original model files unchanged; "
        "no inference benchmark was run."
    )


if __name__ == "__main__":
    main()
