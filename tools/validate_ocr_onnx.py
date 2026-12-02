"""Compare original Paddle, checkpoint CPU export and ONNX on reviewed real crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from tools.ocr_benchmark_bundle import digest, verify


def ctc_text(scores, alphabet):
    ids = scores.argmax(axis=-1).reshape(-1).tolist()
    return "".join(
        alphabet[value]
        for i, value in enumerate(ids)
        if value != 0 and (i == 0 or value != ids[i - 1])
    )


def sample_crops(manifest, count):
    # Round-robin across reviewed pages instead of selecting only one easy page.
    pages = manifest["pages"]
    rows = []
    index = 0
    while len(rows) < count:
        found = False
        for page in pages:
            if index < len(page["tokens"]):
                rows.append((page, page["tokens"][index]))
                found = True
                if len(rows) == count:
                    return rows
        if not found:
            break
        index += 1
    return rows


def native_predictor(directory):
    import paddle.inference as inference

    config = inference.Config(
        str(directory / "inference.json"), str(directory / "inference.pdiparams")
    )
    config.disable_gpu()
    config.disable_mkldnn()
    config.set_cpu_math_library_num_threads(4)
    config.disable_glog_info()
    # Compare unfused saved graph to avoid oneDNN/PIR inference fusion bugs.
    config.switch_ir_optim(False)
    predictor = inference.create_predictor(config)

    def run(image):
        handle = predictor.get_input_handle(predictor.get_input_names()[0])
        handle.reshape(image.shape)
        handle.copy_from_cpu(image)
        predictor.run()
        return predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    output = args.plan.parent
    reference = Path(plan["reference_model_dir"])
    native = Path(plan["native_dir"])
    onnx_dir = Path(plan["onnx_dir"])
    dataset = Path(plan["dataset_dir"])
    manifest = verify(dataset)
    configs = [
        yaml.safe_load((p / "inference.yml").read_text()) for p in [reference, native, onnx_dir]
    ]
    for config in configs[1:]:
        if (
            config["PreProcess"] != configs[0]["PreProcess"]
            or config["PostProcess"] != configs[0]["PostProcess"]
        ):
            raise ValueError("Pre/postprocessing or character dictionary changed during export")
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    from PIL import Image

    onnx.checker.check_model(str(onnx_dir / "inference.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_dir / "inference.onnx"), options, providers=["CPUExecutionProvider"]
    )
    original_run, native_run = native_predictor(reference), native_predictor(native)
    post = configs[0]["PostProcess"]
    alphabet = [""] + post["character_dict"] + ([" "] if post.get("use_space_char", True) else [])
    records = []
    for page, token in sample_crops(manifest, plan["samples"]):
        with Image.open(dataset / page["image"]) as image:
            crop = np.asarray(image.convert("RGB").crop(tuple(token["bbox"])))[:, :, ::-1].copy()
        width = min(3200, max(1, int(np.ceil(48 * crop.shape[1] / crop.shape[0]))))
        padded_width = max(160, int(np.ceil(width / 32)) * 32)
        pixels = cv2.resize(crop, (width, 48)).astype("float32").transpose(2, 0, 1)
        tensor = np.zeros((1, 3, 48, padded_width), dtype="float32")
        tensor[0, :, :, :width] = (pixels / 255 - 0.5) / 0.5
        original = original_run(tensor)
        alternatives = {
            "native_cpu": native_run(tensor),
            "onnx": session.run(None, {session.get_inputs()[0].name: tensor})[0],
        }
        if original.shape[-1] != len(alphabet):
            raise ValueError(f"CTC alphabet size mismatch: {original.shape[-1]} vs {len(alphabet)}")
        row = {
            "page_id": page["id"],
            "bbox": token["bbox"],
            "input_shape": list(tensor.shape),
            "reference_text": ctc_text(original, alphabet),
            "comparisons": {},
        }
        for name, predicted in alternatives.items():
            same_shape = original.shape == predicted.shape
            finite = bool(np.isfinite(predicted).all() and np.isfinite(original).all())
            row["comparisons"][name] = {
                "same_shape": same_shape,
                "finite": finite,
                "allclose": bool(
                    same_shape and finite and np.allclose(original, predicted, atol=1e-4, rtol=1e-3)
                ),
                "max_abs_error": float(np.max(np.abs(original - predicted)))
                if same_shape
                else None,
                "text": ctc_text(predicted, alphabet),
                "text_equal": same_shape
                and ctc_text(original, alphabet) == ctc_text(predicted, alphabet),
            }
        records.append(row)
        print(
            json.dumps(
                {
                    "sample": len(records),
                    "page": page["id"],
                    "passed": all(
                        v["allclose"] and v["text_equal"] for v in row["comparisons"].values()
                    ),
                }
            ),
            flush=True,
        )
    passed = len(records) == plan["samples"] and all(
        v["allclose"] and v["text_equal"] for row in records for v in row["comparisons"].values()
    )
    report = {
        "passed": passed,
        "samples": len(records),
        "dataset_manifest_sha256": digest(dataset / "manifest.json"),
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "atol": 1e-4,
        "rtol": 1e-3,
        "note": "Sampled numerical/text parity; full reviewed-data OCR benchmark still required.",
        "records": records,
    }
    (output / "parity.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not passed:
        raise RuntimeError(
            f"Parity validation failed; inspect {output / 'parity.json'} before benchmarking"
        )
    provenance_path = onnx_dir / "conversion.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["reexported_native_source_files"] = provenance["source_files"]
    provenance["source_files"] = plan["reference_files"]
    provenance["checkpoint_sha256"] = plan["checkpoint_sha256"]
    provenance["reference_equivalence"] = {
        "passed": True,
        "samples": len(records),
        "report_sha256": digest(output / "parity.json"),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
