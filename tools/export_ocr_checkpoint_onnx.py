"""Re-export an existing best OCR checkpoint on CPU, then validate ONNX on real crops.

No training, model download, package installation, or production model replacement.
PaddleOCR source must already exist locally. Plan-only unless --execute is supplied.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import io
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import yaml

from tools.ocr_benchmark_bundle import digest


class MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Checkpoint metadata must contain only primitive values")


def best_metadata(training: Path) -> dict:
    path = training / "best_accuracy.states"
    states = MetadataUnpickler(io.BytesIO(path.read_bytes())).load()
    metric = states.get("best_model_dict", {})
    if states.get("epoch") != metric.get("best_epoch"):
        raise ValueError("best_accuracy.states does not identify its saved best epoch")
    return {"epoch": states["epoch"], "metrics": metric}


def inventory(directory: Path) -> list[dict]:
    return [
        {"path": p.relative_to(directory).as_posix(), "sha256": digest(p)}
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    ]


def export_config(config: dict, checkpoint: Path, destination: Path, dictionary: Path) -> dict:
    config = copy.deepcopy(config)
    if config["Architecture"].get("algorithm") != "SVTR_LCNet":
        raise ValueError("This compatibility export supports SVTR_LCNet recognition only")
    if config["Architecture"]["Head"].get("name") != "MultiHead":
        raise ValueError("Expected the trained MultiHead recognizer")
    if config["PostProcess"].get("name") != "CTCLabelDecode":
        raise ValueError("Expected CTCLabelDecode and the trained character dictionary")
    config["Global"].update(
        use_gpu=False,
        distributed=False,
        checkpoints=str(checkpoint),
        pretrained_model="",
        save_inference_dir=str(destination),
        character_dict_path=str(dictionary),
        export_with_pir=True,
    )
    return config


def primitive_linear(x, weight, bias=None, name=None):
    import paddle

    result = paddle.matmul(x, weight)
    return result if bias is None else paddle.add(result, bias)


def primitive_layer_norm(x, normalized_shape, weight=None, bias=None, epsilon=1e-5, name=None):
    import paddle

    axes = list(range(-len(normalized_shape), 0))
    mean = paddle.mean(x, axis=axes, keepdim=True)
    centered = x - mean
    variance = paddle.mean(centered * centered, axis=axes, keepdim=True)
    result = centered * paddle.rsqrt(variance + epsilon)
    if weight is not None:
        result = result * weight
    return result if bias is None else result + bias


def native_worker(plan: dict) -> None:
    # These substitutions affect only this disposable export process, before tracing.
    # Keep trained affine weights; Paddle2ONNX 2.1 PIR LayerNorm may omit them.
    sys.modules["torch"] = None
    sys.path.insert(0, plan["paddleocr_dir"])
    import paddle
    import paddle.nn.functional as functional
    import paddle.nn.functional.common as common
    import paddle.nn.functional.norm as norm

    if paddle.is_compiled_with_cuda():
        raise RuntimeError("Run this export with the CPU Paddle environment")
    paddle.set_device("cpu")
    paddle.set_flags({"FLAGS_use_legacy_linear": True})
    functional.linear = common.linear = primitive_linear
    functional.layer_norm = norm.layer_norm = primitive_layer_norm
    # LayerNorm.forward keeps its own imported alias; updating functional alone
    # does not replace that binding on Paddle 3.3.
    layer_norm_module = importlib.import_module(paddle.nn.LayerNorm.__module__)
    layer_norm_module.layer_norm = primitive_layer_norm

    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess import build_post_process
    from ppocr.utils.export_model import export

    config = yaml.safe_load(Path(plan["generated_config"]).read_text(encoding="utf-8"))
    decoder = build_post_process(config["PostProcess"], config["Global"])
    n = len(decoder.character)
    config["Architecture"]["Head"]["out_channels_list"] = {
        "CTCLabelDecode": n,
        "SARLabelDecode": n + 2,
        "NRTRLabelDecode": n + 3,
    }
    model = build_model(config["Architecture"])
    params = paddle.load(plan["checkpoint"] + ".pdparams")
    expected = model.state_dict()
    mismatched = [
        key
        for key, value in expected.items()
        if key not in params
        or tuple(params[key].shape) != tuple(value.shape)
        or params[key].dtype != value.dtype
    ]
    if mismatched:
        raise ValueError(f"Checkpoint parameter mismatch; no partial/random load: {mismatched}")
    model.set_state_dict({key: params[key] for key in expected})
    model.eval()
    export(config, base_model=model)
    graph = json.loads((Path(plan["native_dir"]) / "inference.json").read_text())
    operators = []

    def visit(value):
        if isinstance(value, dict):
            name = value.get("#", "")
            if isinstance(name, str) and any(
                name.endswith(op) for op in [".linear_v2", ".layer_norm"]
            ):
                operators.append(name)
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(graph)
    if operators:
        raise RuntimeError(f"Incompatible operators survived compatibility export: {operators}")
    print(f"CPU native export complete; all {len(expected)} model parameters loaded.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--paddleocr-dir", type=Path)
    parser.add_argument("--reference-model-dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker-plan", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_plan:
        native_worker(json.loads(args.worker_plan.read_text(encoding="utf-8")))
        return
    for name in [
        "training_dir",
        "paddleocr_dir",
        "reference_model_dir",
        "dataset_dir",
        "output_dir",
    ]:
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    if not 1 <= args.samples <= 1000:
        parser.error("--samples must be between 1 and 1000")
    training, repo, reference, dataset, output = [
        getattr(args, name).resolve()
        for name in [
            "training_dir",
            "paddleocr_dir",
            "reference_model_dir",
            "dataset_dir",
            "output_dir",
        ]
    ]
    for source in [training, repo, reference, dataset]:
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            parser.error("Output must be separate from all source directories")
    if output.exists():
        parser.error("Output already exists; choose a new directory")
    checkpoint = training / "best_accuracy"
    dictionary = training / "character_dict.generated.txt"
    for path in [
        checkpoint.with_suffix(".pdparams"),
        checkpoint.with_suffix(".states"),
        training / "config.yml",
        dictionary,
        repo / "ppocr/utils/export_model.py",
        reference / "inference.json",
        reference / "inference.pdiparams",
        reference / "inference.yml",
        dataset / "manifest.json",
    ]:
        if not path.is_file():
            parser.error(f"Required existing file missing: {path}")
    best = best_metadata(training)
    plan = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint.with_suffix(".pdparams")),
        "best": best,
        "paddleocr_dir": str(repo),
        "reference_model_dir": str(reference),
        "reference_files": inventory(reference),
        "dataset_dir": str(dataset),
        "samples": args.samples,
        "native_dir": str(output / "native_cpu"),
        "onnx_dir": str(output / "onnx"),
        "generated_config": str(output / "export_config.yml"),
        "config_sha256": digest(training / "config.yml"),
        "dictionary_sha256": digest(dictionary),
    }
    config = export_config(
        yaml.safe_load((training / "config.yml").read_text()),
        checkpoint,
        output / "native_cpu",
        dictionary,
    )
    print(json.dumps({"execute": args.execute, **plan}, indent=2), flush=True)
    if not args.execute:
        print("PLAN ONLY: no models loaded, files created or conversion started.")
        return
    output.mkdir(parents=True)
    plan_path = output / "export_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    Path(plan["generated_config"]).write_text(
        yaml.safe_dump(config, allow_unicode=True), encoding="utf-8"
    )
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        FLAGS_use_legacy_linear="1",
        HF_HUB_OFFLINE="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        POLYGRAPHY_AUTOINSTALL_DEPS="0",
        PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    commands = [
        (
            "native_export",
            [
                sys.executable,
                "-m",
                "tools.export_ocr_checkpoint_onnx",
                "--worker-plan",
                str(plan_path),
            ],
        ),
        (
            "onnx_export",
            [
                sys.executable,
                "-m",
                "tools.export_ocr_onnx",
                "--model-dir",
                plan["native_dir"],
                "--output-dir",
                plan["onnx_dir"],
                "--execute",
            ],
        ),
        ("parity", [sys.executable, "-m", "tools.validate_ocr_onnx", "--plan", str(plan_path)]),
    ]
    for stage, command in commands:
        log_path = output / f"{stage}.log"
        print(f"Starting {stage}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-20:]), flush=True)
            raise RuntimeError(f"{stage} failed ({result.returncode}); see {log_path}")
    if digest(checkpoint.with_suffix(".pdparams")) != plan["checkpoint_sha256"]:
        raise RuntimeError("Source checkpoint changed during export")
    if inventory(reference) != plan["reference_files"]:
        raise RuntimeError("Reference model changed during export")
    print(
        f"Export and real-crop parity validation passed. Report: {output / 'parity.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
