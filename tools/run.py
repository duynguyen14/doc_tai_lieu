"""One foreground supervisor for all three CPU services; Ctrl+C stops its children."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from app.assets import validate_assets
from app.core.config import PROJECT_ROOT, Settings


def wait_ready(url: str | None, process: subprocess.Popen, timeout: int, headers: dict, port: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited with code {process.returncode}; see logs.")
        try:
            if url is None:
                # Uvicorn binds only after successful model preload in lifespan.
                # The public app does not need a separate health HTTP endpoint.
                with socket.create_connection(("127.0.0.1", port), timeout=2):
                    return
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=2) as response:
                if json.load(response).get("ready"):
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Startup exceeded {timeout}s: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr-python", default=sys.executable)
    parser.add_argument("--api-python", default=sys.executable)
    args = parser.parse_args()
    settings = Settings()
    validate_assets(settings)
    # Pre-check all ports before starting anything; never stop another service.
    ports = [settings.cpu_api_port, settings.cpu_ocr_port]
    if settings.production_passport_service_enabled:
        ports.append(settings.cpu_mrz_port)
    if len(ports) != len(set(ports)):
        raise RuntimeError("CPU_API_PORT, CPU_OCR_PORT and CPU_MRZ_PORT must differ.")
    for port in ports:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": str(settings.cpu_student_threads),
        "MKL_NUM_THREADS": str(settings.cpu_student_threads), "OPENBLAS_NUM_THREADS": "2",
        "CPU_ONNX_THREADS": "2", "PYTHONUNBUFFERED": "1",
    })
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    children = []
    logs = []
    services = []
    if settings.production_passport_service_enabled:
        services.append(("mrz", args.ocr_python, "app.passport_mrz_main:app", "127.0.0.1", settings.cpu_mrz_port,
                         f"{settings.production_passport_service_base_url}/readiness", {}))
    services.append(("ocr", args.ocr_python, "app.production_ocr_main:app", "127.0.0.1", settings.cpu_ocr_port,
                     f"{settings.production_ocr_service_base_url}/readiness", {}))
    services.append(("api", args.api_python, "app.production_main:app", settings.cpu_api_host, settings.cpu_api_port,
                     None, {}))

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for name, python, app, host, port, url, headers in services:
            child_env = env.copy()
            if name != "api":
                # Paddle owns its inference thread pool; don't multiply it by OMP.
                child_env["OMP_NUM_THREADS"] = "1"
                child_env["OPENBLAS_NUM_THREADS"] = "1"
                child_env["MKL_NUM_THREADS"] = str(settings.ocr_cpu_threads)
            output = (log_dir / f"cpu-{name}-{port}.log").open("a", encoding="utf-8")
            logs.append(output)
            child = subprocess.Popen(
                [python, "-m", "uvicorn", app, "--host", host, "--port", str(port), "--workers", "1"],
                cwd=PROJECT_ROOT, env=child_env, stdout=output, stderr=subprocess.STDOUT,
            )
            children.append(child)
            print(f"Starting {name}: pid={child.pid} log={output.name}", flush=True)
            wait_ready(url, child, settings.cpu_startup_timeout_seconds, headers, port)
            print(f"Ready: {name}", flush=True)
        print(f"CPU API ready: http://127.0.0.1:{settings.cpu_api_port}/docs", flush=True)
        while True:
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(f"Child PID {child.pid} exited: {child.returncode}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping CPU services...", flush=True)
    finally:
        # Only stop processes created by this supervisor.
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for output in logs:
            output.close()


if __name__ == "__main__":
    main()
