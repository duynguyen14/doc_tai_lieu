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


def test_queue_wait_timeout_queues_concurrent_requests(monkeypatch):
    app = create_production_app(
        Settings(
            _env_file=None,
            production_api_key="test-key",
            cpu_queue_wait_timeout_seconds=5.0,
        )
    )
    service = app.state.production_extraction_service
    service._ready = True
    monkeypatch.setattr(
        service,
        "_remote_ocr_readiness",
        lambda: ProductionReadinessResponse(enabled=True, ready=True, loading=False),
    )
    entered, release = threading.Event(), threading.Event()
    calls = 0

    def work(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test stalled")
        return extraction_result()

    monkeypatch.setattr(service, "_extract_split_locked", work)
    client = TestClient(app)
    headers = {"X-API-Key": "test-key"}

    def post():
        return client.post(
            "/api/v1/document-extractions",
            headers=headers,
            files={"file": ("test.pdf", b"%PDF-1.4\n", "application/pdf")},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(post)
        assert entered.wait(3)
        second = pool.submit(post)
        release.set()
        r1 = first.result(timeout=5)
        r2 = second.result(timeout=5)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert calls == 2


def test_public_app_exposes_only_two_business_endpoints():
    app = create_production_app(Settings(_env_file=None))
    assert set(app.openapi()["paths"]) == {
        "/api/v1/document-extractions",
        "/api/v1/document-extractions/grounded",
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


def test_cpu_llama_server_url_guards_against_gpu_and_remote_hosts():
    with pytest.raises(ValidationError, match="loopback"):
        Settings(_env_file=None, cpu_llama_server_url="http://192.168.10.127:18005")
    with pytest.raises(ValidationError, match="8005"):
        Settings(_env_file=None, cpu_llama_server_url="http://127.0.0.1:8005")
    ok = Settings(_env_file=None, cpu_llama_server_url="http://127.0.0.1:18005")
    assert ok.cpu_llama_server_url == "http://127.0.0.1:18005"


def test_asset_report_validates_onnx_ocr_orientation_and_llama_gguf(tmp_path):
    det = tmp_path / "det"
    rec = tmp_path / "rec"
    stu = tmp_path / "student"
    for d in (det, rec, stu):
        d.mkdir()
    for d in (det, rec):
        (d / "inference.onnx").write_bytes(b"onnx")
        (d / "inference.yml").write_text("Global: {}")
    ori = tmp_path / "ori.onnx"
    ori.write_bytes(b"ori")
    gguf = tmp_path / "student-q8_0.gguf"
    gguf.write_bytes(b"gguf")
    cls_m = tmp_path / "cls.onnx"
    cls_l = tmp_path / "labels.json"
    cls_m.write_bytes(b"cls")
    cls_l.write_text("{}")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (stu / name).write_text("{}")
    settings = Settings(
        _env_file=None,
        page_classifier_model_path=cls_m,
        page_classifier_labels_path=cls_l,
        cpu_ocr_engine="onnxruntime",
        ocr_detection_model_dir=det,
        ocr_recognition_model_dir=rec,
        cpu_orientation_onnx_model_path=ori,
        production_student_model_dir=stu,
        cpu_llama_server_url="http://127.0.0.1:18005",
        cpu_llama_gguf_path=gguf,
    )
    validate_assets(settings, "ocr")
    validate_assets(settings, "student")


def test_compare_e2e_outputs_detects_exact_and_field_diffs():
    from tools.benchmark_e2e_pdf_cpu_vs_gpu import compare_e2e_outputs

    gpu = {
        "multi_source_output": {"note": {"note_number": ["10/26"]}, "applicants": [{"full_name": ["A"]}]},
        "compact_model_output": {"n": {"no": "10/26"}, "a": [{"nm": "A"}]},
        "passport_results": [{"fields": {"document_number": "P123"}}],
    }
    cpu = copy_dict = json.loads(json.dumps(gpu))
    assert compare_e2e_outputs(gpu, cpu)["multi_source_exact_match"] is True
    copy_dict["multi_source_output"]["note"]["note_number"] = ["11/26"]
    diff = compare_e2e_outputs(gpu, copy_dict)
    assert diff["multi_source_exact_match"] is False
    assert diff["multi_source_diff_count"] == 1
    assert diff["passport_numbers_match"] is True


def test_openvino_ocr_config_and_assets_validate(tmp_path):
    det = tmp_path / "det"
    rec = tmp_path / "rec"
    for d in (det, rec):
        d.mkdir()
        (d / "inference.onnx").write_bytes(b"onnx")
        (d / "inference.yml").write_text("Global: {}")
    ori = tmp_path / "ori.onnx"
    ori.write_bytes(b"ori")
    cls_m = tmp_path / "cls.onnx"
    cls_l = tmp_path / "labels.json"
    cls_m.write_bytes(b"cls")
    cls_l.write_text("{}")
    settings = Settings(
        _env_file=None,
        page_classifier_model_path=cls_m,
        page_classifier_labels_path=cls_l,
        cpu_ocr_engine="openvino",
        cpu_ocr_page_workers=2,
        cpu_ocr_numa_node=1,
        cpu_ocr_cpu_cores="20-39",
        ocr_detection_model_dir=det,
        ocr_recognition_model_dir=rec,
        cpu_orientation_onnx_model_path=ori,
    )
    validate_assets(settings, "ocr")
    assert settings.cpu_ocr_engine == "openvino"
    assert settings.cpu_ocr_page_workers == 2
    assert settings.cpu_ocr_numa_node == 1
    assert settings.cpu_ocr_cpu_cores == "20-39"


def test_draft_student_gpu_guardrail_and_server_command(tmp_path):
    from tools.benchmark_student_llama import server_command
    from tools.train_draft_student import validate_gpu_guardrail

    with pytest.raises(ValueError, match="GPU 0"):
        validate_gpu_guardrail(0, allow_gpu_0=False)
    validate_gpu_guardrail(1, allow_gpu_0=False)
    validate_gpu_guardrail(0, allow_gpu_0=True)

    fake_bin = tmp_path / "llama-server"
    fake_gguf = tmp_path / "target.gguf"
    fake_draft = tmp_path / "draft.gguf"
    for f in (fake_bin, fake_gguf, fake_draft):
        f.write_bytes(b"x")
    args = SimpleNamespace(
        numa_node=None,
        cpu_cores=None,
        load_mode="auto",
        kv_type="f16",
        flash_attn="on",
        spec_type="none",
        spec_ngram_n=None,
        spec_ngram_m=None,
        llama_server=fake_bin,
        cpu_port=18005,
        threads=8,
        batch_threads=20,
        context=4096,
        draft_model=fake_draft,
        draft_n_max=8,
        draft_n_min=1,
        draft_p_min=0.5,
        draft_threads=8,
        draft_batch_threads=20,
        draft_kv_type="f16",
    )
    cmd = server_command(args, fake_gguf)
    assert "--spec-type" in cmd and "draft-simple" in cmd
    assert "--spec-draft-model" in cmd
    assert str(fake_draft.resolve()) in cmd
    assert "--spec-draft-n-max" in cmd and "8" in cmd
    assert "--spec-draft-threads" in cmd and "8" in cmd
    s = Settings(_env_file=None, cpu_llama_cache_ram_mib=256)
    assert s.cpu_llama_cache_ram_mib == 256
