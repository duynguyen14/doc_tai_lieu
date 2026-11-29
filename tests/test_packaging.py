import json
from pathlib import Path
import subprocess
import sys
import shutil

import pytest

from app.core.config import PROJECT_ROOT
from tools import offline


def test_offline_install_verifies_hashes_before_invoking_pip(tmp_path, monkeypatch):
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    wheel = wheelhouse / "example-1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel-data")
    manifest = {"target": offline.identity(), "requirements_sha256": {},
                "wheels": {wheel.name: offline.digest(wheel)}}
    (wheelhouse / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["offline", "install", "--wheelhouse", str(wheelhouse)])
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append(command))
    offline.main()
    assert "--no-index" in calls[0]
    assert calls[1][-2:] == ["pip", "check"]
    wheel.write_bytes(b"corrupted")
    calls.clear()
    with pytest.raises(SystemExit, match="SHA-256"):
        offline.main()
    assert not calls


def test_linux_wheels_are_rejected_on_windows(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text(json.dumps({
        "target": {"system": "OtherOS", "machine": "x86_64", "python": [3, 13]},
    }))
    monkeypatch.setattr(sys, "argv", ["offline", "verify", "--wheelhouse", str(tmp_path)])
    with pytest.raises(SystemExit, match="does not match"):
        offline.main()


def test_project_does_not_import_parent_repository():
    import ast
    for path in (PROJECT_ROOT / "app").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("app.db", "sqlalchemy", "pyodbc", "vllm"))
                if node.module.startswith("app."):
                    module = PROJECT_ROOT.joinpath(*node.module.split("."))
                    assert module.with_suffix(".py").is_file() or (module / "__init__.py").is_file()


def test_example_config_can_be_used_without_gpu_variables():
    from app.core.config import Settings
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")
    assert settings.production_student_model_path == PROJECT_ROOT / "models/student/merged_model"
    assert settings.cpu_api_port == 18002
    assert settings.production_require_gpu is False
    assert settings.ocr_runtime_device.value == "cpu"


def test_gitignore_keeps_inference_code_and_excludes_model_weights(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is needed to verify packaging rules")
    subprocess.run([git, "init", "--quiet", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text((PROJECT_ROOT / ".gitignore").read_text())
    source = tmp_path / "app/models/onnx_page_classifier.py"
    source.parent.mkdir(parents=True)
    source.touch()
    weights = tmp_path / "models/weights.json"
    weights.parent.mkdir()
    weights.touch()
    code_result = subprocess.run([git, "-C", str(tmp_path), "check-ignore", str(source)], capture_output=True)
    weights_result = subprocess.run([git, "-C", str(tmp_path), "check-ignore", str(weights)], capture_output=True)
    assert code_result.returncode == 1, "app/models must be shipped as source code"
    assert weights_result.returncode == 0, "root models must remain excluded"
