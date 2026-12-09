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


def should_launch_llama(settings: Settings) -> bool:
    needs_llm = settings.cpu_extraction_engine == "llm" or (
        settings.cpu_extraction_engine in {"ser_re", "ser_pointer"} and settings.cpu_kie_llm_fallback_enabled
    )
    return bool(needs_llm and settings.cpu_llama_server_url
                and settings.cpu_llama_server_bin and settings.cpu_llama_gguf_path)


def check_ports(ports: list[int]) -> None:
    for port in ports:
        with socket.socket() as listener:
            if sys.platform == "win32":
                # SO_REUSEADDR on Windows can steal an active listener. Keep
                # exclusive ownership there; Linux reuse only admits TIME_WAIT.
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))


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
    launch_llama = should_launch_llama(settings)
    if launch_llama:
        ports.append(settings.cpu_llama_port)
    if len(ports) != len(set(ports)):
        raise RuntimeError("CPU service ports must differ.")
    check_ports(ports)
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": str(settings.cpu_kie_threads if settings.cpu_extraction_engine in {"ser_re", "ser_pointer"} else settings.cpu_student_threads),
        "MKL_NUM_THREADS": str(settings.cpu_kie_threads if settings.cpu_extraction_engine in {"ser_re", "ser_pointer"} else settings.cpu_student_threads), "OPENBLAS_NUM_THREADS": "2",
        "CPU_ONNX_THREADS": "2", "PYTHONUNBUFFERED": "1",
    })
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    children = []
    logs = []
    def _build_llama_cmd() -> list[str]:
        import shutil

        bin_path = settings.resolve_optional_project_path(settings.cpu_llama_server_bin)
        gguf_path = settings.resolve_optional_project_path(settings.cpu_llama_gguf_path)
        if bin_path is None or not bin_path.is_file():
            raise RuntimeError(f"Missing CPU_LLAMA_SERVER_BIN: {bin_path}")
        if gguf_path is None or not gguf_path.is_file():
            raise RuntimeError(f"Missing CPU_LLAMA_GGUF_PATH: {gguf_path}")
        prefix: list[str] = []
        load_mode = "auto"
        if settings.cpu_llama_numa_node is not None and settings.cpu_llama_cpu_cores:
            numactl = shutil.which("numactl")
            if numactl:
                prefix = [
                    numactl,
                    f"--physcpubind={settings.cpu_llama_cpu_cores}",
                    f"--membind={settings.cpu_llama_numa_node}",
                ]
                load_mode = "none"
        cmd = prefix + [
            str(bin_path),
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(settings.cpu_llama_port),
            "-ngl", "0",
            "-t", str(settings.cpu_llama_threads),
            "-tb", str(settings.cpu_llama_batch_threads),
            "-c", str(settings.cpu_llama_context),
            "--parallel", "1",
            "-ctk", settings.cpu_llama_kv_type,
            "-ctv", settings.cpu_llama_kv_type,
            "--flash-attn", settings.cpu_llama_flash_attn,
            "--cache-ram", str(settings.cpu_llama_cache_ram_mib),
            "--no-context-shift",
            "--offline",
            "--no-webui",
            "--load-mode", load_mode,
        ]
        if settings.cpu_llama_draft_gguf_path is not None:
            draft_path = settings.resolve_optional_project_path(settings.cpu_llama_draft_gguf_path)
            if draft_path is None or not draft_path.is_file():
                raise RuntimeError(f"Missing CPU_LLAMA_DRAFT_GGUF_PATH: {draft_path}")
            cmd += [
                "--spec-type", "draft-simple",
                "--spec-draft-model", str(draft_path),
                "--spec-draft-ngl", "0",
                "--spec-draft-type-k", settings.cpu_llama_kv_type,
                "--spec-draft-type-v", settings.cpu_llama_kv_type,
                "--spec-draft-n-max", str(settings.cpu_llama_draft_n_max),
                "--spec-draft-n-min", str(settings.cpu_llama_draft_n_min),
                "--spec-draft-p-min", str(settings.cpu_llama_draft_p_min),
            ]
            if settings.cpu_llama_draft_threads is not None:
                cmd += ["--spec-draft-threads", str(settings.cpu_llama_draft_threads)]
            if settings.cpu_llama_draft_batch_threads is not None:
                cmd += ["--spec-draft-threads-batch", str(settings.cpu_llama_draft_batch_threads)]
        return cmd

    services = []
    if launch_llama:
        services.append(("llama", None, None, "127.0.0.1", settings.cpu_llama_port,
                         f"http://127.0.0.1:{settings.cpu_llama_port}/health", {}))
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
            if name == "llama":
                child_env["OMP_NUM_THREADS"] = str(settings.cpu_llama_threads)
                child_env["OPENBLAS_NUM_THREADS"] = "1"
                cmd = _build_llama_cmd()
            else:
                if name != "api":
                    child_env["OMP_NUM_THREADS"] = "1"
                    child_env["OPENBLAS_NUM_THREADS"] = "1"
                    child_env["MKL_NUM_THREADS"] = str(settings.ocr_cpu_threads)
                prefix = []
                if (
                    name == "ocr"
                    and settings.cpu_ocr_numa_node is not None
                    and settings.cpu_ocr_cpu_cores
                ):
                    import shutil

                    numactl = shutil.which("numactl")
                    if numactl:
                        prefix = [
                            numactl,
                            f"--physcpubind={settings.cpu_ocr_cpu_cores}",
                            f"--membind={settings.cpu_ocr_numa_node}",
                        ]
                workers = (
                    settings.cpu_api_workers
                    if name == "api"
                    else (settings.cpu_ocr_workers if name == "ocr" else 1)
                )
                cmd = prefix + [
                    python,
                    "-m",
                    "uvicorn",
                    app,
                    "--host",
                    host,
                    "--port",
                    str(port),
                    "--workers",
                    str(workers),
                ]
            output = (log_dir / f"cpu-{name}-{port}.log").open("a", encoding="utf-8")
            logs.append(output)
            child = subprocess.Popen(
                cmd, cwd=PROJECT_ROOT, env=child_env, stdout=output, stderr=subprocess.STDOUT,
            )
            children.append(child)
            print(f"Starting {name}: pid={child.pid} log={output.name}", flush=True)
            if name == "llama":
                deadline = time.monotonic() + settings.cpu_startup_timeout_seconds
                while time.monotonic() < deadline:
                    if child.poll() is not None:
                        raise RuntimeError(f"llama-server exited with code {child.returncode}; see logs.")
                    try:
                        with urllib.request.urlopen(url, timeout=2) as resp:
                            if resp.status == 200:
                                break
                    except Exception:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"llama-server startup exceeded {settings.cpu_startup_timeout_seconds}s")
            else:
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
