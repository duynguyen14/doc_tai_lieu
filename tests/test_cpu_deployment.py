from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import threading
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.assets import asset_report, validate_assets
from app.core.config import Settings
from app.production_main import create_production_app
from app.schemas.production_extraction import (
    MultiValueBusinessNote, MultiValueBusinessOutput, ProductionExtractionResponse,
    ProductionReadinessResponse, ProductionTiming,
)
from app.schemas.student_extraction import student_target_to_compact_document
from app.services.cpu_student import CpuStudentRuntime
from app.services.exceptions import ProductionExtractionError


TARGET = {"n": {"no": "TEST-1", "snd": "Embassy", "rt": "CAP_MOI"}, "a": []}


@pytest.mark.parametrize("key,value", [
    ("ocr_runtime_device", "cuda"), ("production_require_gpu", True),
    ("passport_mrz_ocr_device", "cuda"), ("production_student_api_base_url", "http://localhost:8005/v1"),
])
def test_gpu_settings_are_rejected(key, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{key: value})


def test_private_service_cannot_point_to_gpu_host():
    with pytest.raises(ValidationError, match="loopback"):
        Settings(_env_file=None, production_ocr_service_url="http://192.168.9.127:8001/internal/v1/ocr")


def test_preflight_checks_every_shard_without_model_imports(tmp_path):
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}))
    (tmp_path / "one.safetensors").touch()
    settings = Settings(_env_file=None, production_student_model_dir=tmp_path)
    with pytest.raises(RuntimeError, match="two.safetensors"):
        validate_assets(settings, "student")
    (tmp_path / "two.safetensors").touch()
    validate_assets(settings, "student")


def test_missing_ocr_dir_is_reported_without_downloading(tmp_path):
    settings = Settings(_env_file=None, ocr_detection_model_dir=tmp_path / "missing")
    checks = asset_report(settings, "ocr")
    assert any(c["name"] == "detection.parameters" and not c["ok"] for c in checks)


def extraction_result():
    return ProductionExtractionResponse(
        request_id="test", filename="test.pdf", sha256="test", page_count=1,
        extraction=student_target_to_compact_document(TARGET, case_id="test", document_id="test"),
        compact_model_output=TARGET,
        multi_source_output=MultiValueBusinessOutput(
            note=MultiValueBusinessNote(note_number=["TEST-1"], sender_organization=["Embassy"], request_type_code=["CAP_MOI"]),
            applicants=[],
        ),
        pages=[], timings=ProductionTiming(render_ms=0, orientation_ms=0, classification_ms=0,
            ocr_ms=0, reconstruction_ms=0, extraction_ms=0, total_ms=0), warnings=[],
    )


def test_busy_cpu_returns_429_without_blocking_http(monkeypatch):
    app = create_production_app(Settings(_env_file=None, production_api_key="test-key"))
    service = app.state.production_extraction_service
    service._ready = True
    monkeypatch.setattr(service, "_remote_ocr_readiness", lambda: ProductionReadinessResponse(enabled=True, ready=True, loading=False))
    entered, release = threading.Event(), threading.Event()

    def work(**kwargs):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Test stalled")
        return extraction_result()

    monkeypatch.setattr(service, "_extract_split_locked", work)
    client = TestClient(app)
    headers = {"X-API-Key": "test-key"}

    def post():
        return client.post("/api/v1/document-extractions", headers=headers,
                           files={"file": ("test.pdf", b"%PDF-1.4\n", "application/pdf")})

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(post)
        try:
            assert entered.wait(3)
            assert post().status_code == 429
            assert client.get("/api/v1/document-extractions/readiness", headers=headers).status_code == 404
        finally:
            release.set()
        result = first.result(timeout=3)
    assert result.status_code == 200
    assert result.json()["note"]["request_type_code"] == ["CAP_MOI"]


def test_public_app_exposes_only_two_business_endpoints():
    app = create_production_app(Settings(_env_file=None))
    assert set(app.openapi()["paths"]) == {
        "/api/v1/document-extractions",
        "/api/v1/document-extractions/debug",
    }
    assert all("post" in endpoint for endpoint in app.openapi()["paths"].values())


def test_invalid_upload_is_rejected_and_auth_is_required():
    app = create_production_app(Settings(_env_file=None, production_api_key="test-key"))
    client = TestClient(app)
    assert client.post("/api/v1/document-extractions/debug").status_code == 401
    service = app.state.production_extraction_service
    service.readiness = lambda: ProductionReadinessResponse(enabled=True, ready=True, loading=False)
    response = client.post("/api/v1/document-extractions/debug", headers={"X-API-Key": "test-key"},
                           json={"filename": "fake.pdf", "file_base64": "bm90IGEgcGRm"})
    assert response.status_code == 400


def fake_runtime(raw, tokens, limit=10):
    class Tokens(list):
        @property
        def shape(self):
            return (len(self),)

    class Generated:
        def __getitem__(self, key):
            return Tokens(tokens)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return "prompt"

        def __call__(self, prompt, **kwargs):
            return {"input_ids": SimpleNamespace(shape=(1, 20))}

        def decode(self, values, **kwargs):
            return raw

    runtime = CpuStudentRuntime.__new__(CpuStudentRuntime)
    runtime.tokenizer = Tokenizer()
    runtime.max_input_tokens = 100
    runtime.max_new_tokens = limit
    runtime.stop_token_ids = [99]
    runtime.torch = SimpleNamespace(inference_mode=nullcontext)
    runtime.generation_config = object()
    runtime.model = SimpleNamespace(generate=lambda **kwargs: Generated())
    return runtime


def test_cpu_generation_rejects_truncation_and_wrong_schema():
    with pytest.raises(ProductionExtractionError, match="truncated"):
        fake_runtime('{"n":', [1, 2, 3], limit=3).generate("text")
    with pytest.raises(ProductionExtractionError, match="invalid JSON/schema"):
        fake_runtime('{"n":{},"a":[]}', [1, 99]).generate("text")
    value, count, _ = fake_runtime(json.dumps(TARGET), [1, 99]).generate("text")
    assert value == TARGET
    assert count == 2


def test_cpu_ocr_and_orientation_disable_onednn_by_default(monkeypatch):
    from app.models import paddle_ocr_engine, paddle_orientation

    calls = []

    def model(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(
        PaddleOCR=model, DocImgOrientationClassification=model,
    ))
    monkeypatch.setattr(paddle_ocr_engine, "prepare_paddlex_runtime", lambda settings: None)
    monkeypatch.setattr(paddle_orientation, "prepare_paddlex_runtime", lambda settings: None)
    settings = Settings(_env_file=None, ocr_detection_model_dir=None,
                        ocr_recognition_model_dir=None, ocr_orientation_model_dir=None)
    paddle_ocr_engine.PaddleOcrEngine(settings)
    paddle_orientation.PaddleOrientationClassifier(settings, device="cpu")
    assert len(calls) == 2
    assert all(call["enable_mkldnn"] is False for call in calls)
    assert all(call["device"] == "cpu" for call in calls)
