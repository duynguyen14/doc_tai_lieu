"""Package existing local KIE v2 artifacts without downloads or source changes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(ser_source, re_source, encoder_config, output_dir):
    config = json.loads((re_source / "config.json").read_text(encoding="utf-8"))
    if config.get("architecture") != "transformer_layout_re_v2":
        raise ValueError("Expected a transformer_layout_re_v2 checkpoint.")
    model_config = json.loads(encoder_config.read_text(encoding="utf-8"))
    if model_config.get("model_type") != "xlm-roberta":
        raise ValueError("Encoder configuration differs from the v2 training architecture.")
    copies = []
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        copies.append((ser_source / name, output_dir / "ser" / name))
    processor = ser_source / "processor_config.json"
    if not processor.is_file():
        processor = ser_source / "preprocessor_config.json"
    copies.append((processor, output_dir / "ser" / processor.name))
    for name in ("model.pt", "config.json"):
        copies.append((re_source / name, output_dir / "re" / name))
    for path in (re_source / "tokenizer").iterdir():
        if path.is_file():
            copies.append((path, output_dir / "re" / "tokenizer" / path.name))
    copies.append((encoder_config, output_dir / "re" / "encoder_config" / "config.json"))
    for source, target in copies:
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists() and digest(source) != digest(target):
            raise ValueError(f"Different artifact already exists: {target}")
    manifest = []
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            staging = target.with_suffix(target.suffix + ".part")
            shutil.copyfile(source, staging)
            if digest(staging) != digest(source):
                raise ValueError(f"Copy hash mismatch: {source}")
            staging.replace(target)
        manifest.append(
            {
                "path": str(target.relative_to(output_dir)),
                "sha256": digest(target),
                "bytes": target.stat().st_size,
            }
        )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ser-source", type=Path, required=True)
    parser.add_argument("--re-source", type=Path, required=True)
    parser.add_argument("--encoder-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/kie_v2"))
    args = parser.parse_args()
    manifest = prepare(
        args.ser_source.resolve(),
        args.re_source.resolve(),
        args.encoder_config.resolve(),
        args.output_dir.resolve(),
    )
    print(
        json.dumps(
            {
                "files": len(manifest),
                "bytes": sum(i["bytes"] for i in manifest),
                "output_dir": str(args.output_dir.resolve()),
            }
        )
    )


if __name__ == "__main__":
    main()
