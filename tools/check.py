from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys

from app.assets import asset_report
from app.core.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local CPU artifacts without loading models.")
    parser.add_argument("--runtime", action="store_true", help="Also import CPU ML libraries (no model load).")
    args = parser.parse_args()
    settings = Settings()
    report = {"platform": platform.platform(), "python": sys.version, "assets": asset_report(settings)}
    failed = any(not item["ok"] for item in report["assets"])
    if args.runtime:
        versions = {}
        for name in ("torch", "transformers", "paddlepaddle", "paddleocr", "onnxruntime"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "MISSING"
                failed = True
        report["versions"] = versions
        # Use subprocesses to avoid mixing native Paddle and Torch libraries here.
        import subprocess
        for name, command in {
            "torch": "import torch; print('CUDA build:', torch.version.cuda); print('CPU threads:', torch.get_num_threads())",
            "paddle": "import paddle; print('CUDA build:', paddle.is_compiled_with_cuda())",
            "onnx": "import onnxruntime; print(onnxruntime.get_available_providers())",
        }.items():
            result = subprocess.run([sys.executable, "-c", "import app; " + command], capture_output=True, text=True)
            report[name] = {"ok": result.returncode == 0, "stdout": result.stdout, "stderr": result.stderr}
            failed |= result.returncode != 0
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
