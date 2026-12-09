"""Read-only preflight for local artifacts; this module never downloads models."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import Settings


def asset_report(settings: Settings, group: str = "all") -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def check(label: str, path: Path | None) -> None:
        checks.append({"name": label, "path": str(path), "ok": bool(path and path.is_file())})

    def paddle(label: str, value: Path | None) -> None:
        directory = settings.resolve_optional_project_path(value)
        if directory is None:
            check(label, None)
            return
        graph = directory / "inference.json"
        if not graph.is_file():
            graph = directory / "inference.pdmodel"
        check(f"{label}.graph", graph)
        check(f"{label}.parameters", directory / "inference.pdiparams")
        check(f"{label}.config", directory / "inference.yml")

    def onnx_model(label: str, value: Path | None) -> None:
        directory = settings.resolve_optional_project_path(value)
        if directory is None:
            check(label, None)
            return
        check(f"{label}.onnx", directory / "inference.onnx")
        check(f"{label}.config", directory / "inference.yml")

    if group in {"all", "ocr"}:
        check("classifier", settings.page_classifier_model_resolved_path)
        check("classifier_labels", settings.page_classifier_labels_resolved_path)
        if settings.cpu_ocr_engine in {"onnxruntime", "openvino"}:
            onnx_model("detection", settings.ocr_detection_model_dir)
            onnx_model("recognition", settings.ocr_recognition_model_dir)
        else:
            paddle("detection", settings.ocr_detection_model_dir)
            paddle("recognition", settings.ocr_recognition_model_dir)
        if settings.cpu_orientation_onnx_model_path is not None:
            check(
                "orientation.onnx",
                settings.resolve_optional_project_path(settings.cpu_orientation_onnx_model_path),
            )
        else:
            paddle("orientation", settings.ocr_orientation_model_dir)
    if group == "mrz" or (group == "all" and settings.production_passport_service_enabled):
        check("mrz_detector", settings.passport_mrz_detector_model_resolved_path)
        paddle("mrz_recognition", settings.passport_mrz_ocr_model_resolved_path)
        check("mrz_dictionary", settings.passport_mrz_ocr_dict_resolved_path)
    if group in {"all", "ocr"} and settings.production_visa_form_enabled:
        check("visa_form_detector", settings.resolve_optional_project_path(settings.visa_form_model_path))
    if group in {"all", "student", "extraction"} and settings.cpu_extraction_engine == "llm":
        directory = settings.production_student_model_path
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            check(f"student.{name}", directory / name)
        if settings.cpu_llama_server_url:
            if settings.cpu_llama_gguf_path is not None:
                check(
                    "student.gguf",
                    settings.resolve_optional_project_path(settings.cpu_llama_gguf_path),
                )
            if settings.cpu_llama_draft_gguf_path is not None:
                check(
                    "student.draft_gguf",
                    settings.resolve_optional_project_path(settings.cpu_llama_draft_gguf_path),
                )
        else:
            index = directory / "model.safetensors.index.json"
            if index.is_file():
                try:
                    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                    shards = set(mapping.values())
                    if not shards:
                        raise ValueError("Empty safetensors index")
                    for shard in sorted(shards):
                        path = (directory / shard).resolve()
                        if not path.is_relative_to(directory.resolve()):
                            raise ValueError("Shard path escapes model directory")
                        check(f"student.{shard}", path)
                except (ValueError, KeyError, TypeError) as exc:
                    checks.append({"name": "student.index", "path": str(index), "ok": False, "error": str(exc)})
            else:
                check("student.weights", directory / "model.safetensors")
    if group in {"all", "student", "extraction"} and settings.cpu_extraction_engine == "ser_pointer":
        ptr_dir = settings.resolve_project_path(settings.cpu_pointer_model_dir)
        backbone = ptr_dir / "backbone"
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
            check(f"pointer.backbone.{name}", backbone / name)
        processor = backbone / "processor_config.json"
        check("pointer.backbone.processor", processor if processor.is_file() else backbone / "preprocessor_config.json")
        check("pointer.heads", ptr_dir / "heads.pt")
        check("pointer.config", ptr_dir / "pointer_config.json")
    if group in {"all", "student", "extraction"} and settings.cpu_extraction_engine == "ser_re":
        ser = settings.resolve_project_path(settings.cpu_ser_model_dir)
        re = settings.resolve_project_path(settings.cpu_re_model_dir)
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
            check(f"ser.{name}", ser / name)
        processor = ser / "processor_config.json"
        check("ser.processor", processor if processor.is_file() else ser / "preprocessor_config.json")
        check("re.weights", re / "model.pt")
        check("re.config", re / "config.json")
        if (re / "config.json").is_file():
            try:
                architecture = json.loads((re / "config.json").read_text(encoding="utf-8")).get("architecture")
                if architecture == "transformer_layout_re_v2":
                    check("re.encoder_config", re / "encoder_config" / "config.json")
                    for name in ("tokenizer.json", "tokenizer_config.json"):
                        check(f"re.{name}", re / "tokenizer" / name)
            except (ValueError, TypeError, AttributeError):
                checks.append({"name": "re.config_valid", "path": str(re / "config.json"), "ok": False})
    if group in {"all", "student", "extraction"}:
        check("catalog", settings.resolve_project_path(settings.production_catalog_path))
    return checks


def validate_assets(settings: Settings, group: str = "all") -> None:
    missing = [item for item in asset_report(settings, group) if not item["ok"]]
    if missing:
        detail = "\n".join(f"{item['name']}: {item['path']}" for item in missing)
        raise RuntimeError(f"Missing/invalid local CPU artifacts; downloads are disabled:\n{detail}")
