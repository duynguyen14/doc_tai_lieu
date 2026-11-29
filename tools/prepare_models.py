"""Reuse existing Linux artifacts without downloading or copying old checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from app.assets import validate_assets
from app.core.config import PROJECT_ROOT, Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Existing GPU project, e.g. /home/nab/tailieu")
    parser.add_argument("--paddlex-cache", type=Path, default=Path.home() / ".paddlex" / "official_models")
    parser.add_argument("--student-dir", type=Path, help="Override the merged Qwen directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--link", action="store_true", help="Write absolute paths only; no symlinks or model copies")
    mode.add_argument("--copy", action="store_true", help="Copy only inference artifacts into portable models/")
    parser.add_argument("--overwrite-env", action="store_true")
    args = parser.parse_args()
    root = args.source_root.resolve()
    cache = args.paddlex_cache.resolve()
    source_map = {
        "PAGE_CLASSIFIER_MODEL_PATH": root / "models/page_classifier/model.onnx",
        "PAGE_CLASSIFIER_LABELS_PATH": root / "models/page_classifier/labels.json",
        "OCR_DETECTION_MODEL_DIR": cache / "PP-OCRv6_medium_det",
        "OCR_RECOGNITION_MODEL_DIR": root / "output/ocr_recognition_latin_ppocrv5_mobile_phase3_v3/inference",
        "OCR_ORIENTATION_MODEL_DIR": cache / "PP-LCNet_x1_0_doc_ori",
        "PASSPORT_MRZ_DETECTOR_MODEL_PATH": root / "models/passport_mrz/detector.onnx",
        "PASSPORT_MRZ_OCR_MODEL_DIR": root / "models/passport_mrz/recognition",
        "PASSPORT_MRZ_OCR_DICT_PATH": root / "models/passport_mrz/recognition/mrz_dict.txt",
        "PRODUCTION_STUDENT_MODEL_DIR": (args.student_dir or root / "output/student_extractor_qwen3_1_7b_augmented_v9/merged_model").resolve(),
    }
    # Validate source artifacts before writing anything.
    validate_assets(Settings(_env_file=None, **{key.lower(): value for key, value in source_map.items()}))
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists() and not args.overwrite_env:
        raise SystemExit(".env exists. Review it or use --overwrite-env explicitly.")
    values = {key: str(value) for key, value in source_map.items()}
    if args.copy:
        defaults = Settings(_env_file=None)
        targets = {
            "PAGE_CLASSIFIER_MODEL_PATH": defaults.page_classifier_model_path,
            "PAGE_CLASSIFIER_LABELS_PATH": defaults.page_classifier_labels_path,
            "OCR_DETECTION_MODEL_DIR": defaults.ocr_detection_model_dir,
            "OCR_RECOGNITION_MODEL_DIR": defaults.ocr_recognition_model_dir,
            "OCR_ORIENTATION_MODEL_DIR": defaults.ocr_orientation_model_dir,
            "PASSPORT_MRZ_DETECTOR_MODEL_PATH": defaults.passport_mrz_detector_model_path,
            "PASSPORT_MRZ_OCR_MODEL_DIR": defaults.passport_mrz_ocr_model_dir,
            "PRODUCTION_STUDENT_MODEL_DIR": defaults.production_student_model_dir,
        }
        for key, relative in targets.items():
            destination = PROJECT_ROOT / relative
            if destination.exists():
                raise SystemExit(f"Refusing to overwrite existing model artifact: {destination}")
        for key, relative in targets.items():
            source = source_map[key]
            destination = PROJECT_ROOT / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)
            values[key] = relative.as_posix()
        values["PASSPORT_MRZ_OCR_DICT_PATH"] = defaults.passport_mrz_ocr_dict_path.as_posix()
    template = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    lines = []
    for line in template.splitlines():
        key = line.split("=", 1)[0]
        if key in values:
            # Forward slashes also work on Windows; quote paths containing spaces.
            value = values[key].replace("\\", "/")
            line = f'{key}="{value}"'
        lines.append(line)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Prepared CPU .env: {env_path}")
    print("Mode:", "portable copies" if args.copy else "absolute source paths (Linux test only)")
    print("Next: python -m tools.check --runtime")


if __name__ == "__main__":
    main()
