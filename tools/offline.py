"""Download platform-specific CPU wheels, then verify/install them without Internet."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def identity() -> dict:
    return {"system": platform.system(), "machine": platform.machine().lower(),
            "python": list(sys.version_info[:2])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "verify", "install"])
    parser.add_argument("--wheelhouse", type=Path, default=PROJECT_ROOT / "wheelhouse")
    args = parser.parse_args()
    directory = args.wheelhouse.resolve()
    manifest = directory / "manifest.json"
    if args.action == "download":
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise SystemExit("Use an empty wheelhouse; avoid mixing versions/platforms.")
        subprocess.run([
            sys.executable, "-m", "pip", "download", "--only-binary=:all:",
            "--dest", str(directory), "-r", str(PROJECT_ROOT / "requirements.txt"),
        ], check=True)
        wheels = sorted(directory.glob("*.whl"))
        data = {"target": identity(), "requirements_sha256": {
            p.name: digest(p) for p in PROJECT_ROOT.glob("requirements*.txt") if "dev" not in p.name
        }, "wheels": {p.name: digest(p) for p in wheels}}
        manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Downloaded {len(wheels)} wheels for {data['target']}; manifest={manifest}")
        return
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["target"] != identity():
        raise SystemExit(f"Wheelhouse target {data['target']} does not match {identity()}")
    for name, expected in data["wheels"].items():
        path = directory / name
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f"Wheel missing or SHA-256 mismatch: {name}")
    for name, expected in data["requirements_sha256"].items():
        if digest(PROJECT_ROOT / name) != expected:
            raise SystemExit(f"Requirements changed since download: {name}")
    if {p.name for p in directory.glob("*.whl")} != set(data["wheels"]):
        raise SystemExit("Wheelhouse contains unexpected wheels.")
    print("Wheelhouse platform, Python version and SHA-256 checks passed.")
    if args.action == "install":
        subprocess.run([
            sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(directory),
            "-r", str(PROJECT_ROOT / "requirements.txt"),
        ], check=True)
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
