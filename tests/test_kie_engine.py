"""Unit fixtures are not benchmark/training documents."""

import hashlib
import io
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.assets import asset_report, validate_assets
from app.core.config import Settings
from app.production_main import create_production_app
from app.schemas.production_extraction import (
    MultiValueBusinessApplicant,
    MultiValueBusinessNote,
    MultiValueBusinessOutput,
    ProductionCatalogMappingReport,
    ProductionOcrResponse,
    ProductionOcrTiming,
    KieOcrPage,
)
from app.services.business_catalog import BusinessCatalogMapper
from app.services.cpu_kie import CpuKieRuntime
from app.services.exceptions import ProductionExtractionError
from app.services.kie_output import build_output, date_candidates, person_candidates
from app.services.production_extraction import ProductionExtractionService
from app.services.multi_source_aggregation import build_multi_source_output
from tools.run import should_launch_llama, check_ports


def test_port_preflight_rejects_an_active_listener():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0));listener.listen()
        with pytest.raises(OSError):check_ports([listener.getsockname()[1]])


def test_port_preflight_accepts_an_unused_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0));port=listener.getsockname()[1]
    check_ports([port])


def entity(eid, label, value, token=None):
    return {
        "entity_id": eid,
        "labels": [label],
        "text_spans": [{"start": 0, "end": len(value), "text": value}],
        "ocr_spans": [
            {
                "page_id": "p",
                "ocr_review_token_id": token or eid,
                "start": 0,
                "end": len(value),
                "text": value,
            }
        ],
    }


def test_selection_default_invalid_and_llama_launch():
    s = Settings(
        _env_file=None,
        cpu_llama_server_url="http://127.0.0.1:18005",
        cpu_llama_server_bin=Path("llama"),
        cpu_llama_gguf_path=Path("old.gguf"),
    )
    assert s.cpu_extraction_engine == "llm" and should_launch_llama(s)
    assert not should_launch_llama(s.model_copy(update={"cpu_extraction_engine": "ser_re"}))
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cpu_extraction_engine="typo")


def test_kie_assets_do_not_require_llm_and_ocr_checks_do_not_require_kie(tmp_path):
    ser = tmp_path / "ser"
    re = tmp_path / "re"
    ser.mkdir()
    re.mkdir()
    for name in [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "processor_config.json",
        "model.safetensors",
    ]:
        (ser / name).write_text("{}")
    for name in ["config.json", "model.pt"]:
        (re / name).write_text("{}")
    s = Settings(
        _env_file=None,
        cpu_extraction_engine="ser_re",
        cpu_ser_model_dir=ser,
        cpu_re_model_dir=re,
        production_student_model_dir=tmp_path / "absent",
    )
    validate_assets(s, "extraction")
    assert not any(x["name"].startswith("student.") for x in asset_report(s, "all"))
    (re / "model.pt").unlink()
    with pytest.raises(RuntimeError, match="re.weights"):
        validate_assets(s, "extraction")


def test_initialize_ser_re_never_constructs_student(monkeypatch):
    events = []

    class Runtime:
        model_dir = Path("ser")
        re_dir = Path("re")

        def __init__(self, s):
            events.append("kie")

        def warmup(self):
            events.append("warmup")

    monkeypatch.setattr("app.services.cpu_kie.CpuKieRuntime", Runtime)

    def forbidden(*args, **kwargs):
        raise AssertionError("LLM must not load")

    monkeypatch.setattr("app.services.production_extraction.LlamaServerStudentRuntime", forbidden)
    s = Settings(
        _env_file=None,
        cpu_extraction_engine="ser_re",
        cpu_llama_server_url="http://127.0.0.1:18005",
    )
    service = ProductionExtractionService(s, None)
    try:
        service.initialize()
        assert events == ["kie", "warmup"] and service._student is None
        assert [x.name for x in service._models] == ["ser", "re"]
    finally:
        service.close()


def test_dates_only_complete_and_ambiguous_interpretations_preserved():
    assert date_candidates("2026-10-25") == ["2026-10-25"]
    assert date_candidates("03/04/2026") == ["2026-04-03", "2026-03-04"]
    assert date_candidates("25.10.2026") == ["2026-10-25"]
    assert date_candidates("25 October 2026") == ["2026-10-25"]
    assert date_candidates("ngày 25 tháng 10 năm 2026") == ["2026-10-25"]
    assert date_candidates("31/02/2026") == []
    assert date_candidates("October 2026") == []


def test_candidate_identity_ties_are_not_merged():
    names = [entity("n", "FULL_NAME", "A B"), entity("m", "FULL_NAME", "C D")]
    passport = entity("pp", "PASSPORT_NUMBER", "P123")
    page = {
        "page_id": "p",
        "ocr_image": {"width":100,"height":100},
        "tokens": [
            {"ocr_review_token_id": e["entity_id"], "text":e["text_spans"][0]["text"], "bbox": [0, 0, 80, 20]}
            for e in names + [passport]
        ],
    }
    record = {"input": {"pages": [page]}, "annotation": {"entities": [names[0], passport]}}
    assert len(person_candidates(record)) == 1
    record["annotation"]["entities"].append(names[1])
    assert len(person_candidates(record)) == 0  # ambiguous mentions do not create extra applicants


def test_catalog_codes_dedupe_and_dynamic_values_remain_arrays():
    ents = [
        entity("n1", "FULL_NAME", "A B"),
        entity("n2", "FULL_NAME", "B A"),
        entity("g1", "GENDER", "Female"),
        entity("g2", "GENDER", "F"),
        entity("c1", "NATIONALITY", "Canada"),
        entity("c2", "NATIONALITY", "CAN"),
    ]
    fields = ["full_name", "full_name", "gender", "gender", "nationality", "nationality"]
    record = {
        "annotation": {"entities": ents, "subjects": [{"subject_id": "p1", "kind": "APPLICANT"}]}
    }
    rels = [
        {
            "subject_id": "p1",
            "entity_id": e["entity_id"],
            "field_key": "applicant." + f,
            "decision": "LINK",
        }
        for e, f in zip(ents, fields)
    ]
    output, report, warnings = build_output(
        record, rels, BusinessCatalogMapper.from_settings(Settings(_env_file=None))
    )
    assert output.applicants[0].full_name == ["A B", "B A"]
    assert output.applicants[0].gender == ["F"] and output.applicants[0].nationality == ["CAN"]
    assert output.note.request_type_code == [None] and any("UNSUPPORTED" in x for x in warnings)


def test_internal_ocr_capture_is_exact_processed_image_in_ram(monkeypatch, tmp_path):
    from app.services.ocr_batch import recognize_pages_in_memory

    module = ModuleType("app.models.ocr_preprocessing")
    module.prepare_ocr_image = lambda image, **kwargs: SimpleNamespace(
        image=image.crop((10, 5, 90, 45))
    )
    monkeypatch.setitem(sys.modules, "app.models.ocr_preprocessing", module)
    original = Image.new("RGB", (100, 50), "white")

    class OCR:
        def predict_images(self, images):
            assert images[0].size == (80, 40)
            return [[SimpleNamespace(bbox=(0, 0, 79, 39))]]

    try:
        result = recognize_pages_in_memory(
            [SimpleNamespace(image=original, content_detection=None)],
            settings=Settings(_env_file=None),
            ocr=OCR(),
            capture_images=True,
        )
        assert result.image_sizes_by_page == [(80, 40)]
        with Image.open(io.BytesIO(result.images_by_page[0])) as image:
            assert image.size == (80, 40)
        assert not list(tmp_path.iterdir()) and original.size == (100, 50)
    finally:
        original.close()


def test_missing_kie_inputs_is_not_a_silent_llm_fallback():
    runtime = CpuKieRuntime.__new__(CpuKieRuntime)
    with pytest.raises(ProductionExtractionError, match="restart"):
        runtime.extract(SimpleNamespace(kie_pages=[], reconstructed_text="text"), "case", None)


def test_refinement_path_captures_selected_upscaled_image(monkeypatch):
    from app.services.production_ocr import ProductionOcrService

    module = ModuleType("app.models.ocr_preprocessing")
    module.prepare_ocr_image = lambda image, scale, **kw: SimpleNamespace(
        image=Image.new("RGB", (int(80 * scale), int(40 * scale)), "white")
    )
    module.ocr_quality_score = lambda tokens: 1.0
    module.recommended_upscale = lambda tokens, **kw: 2.0

    def png(image):
        b = io.BytesIO()
        image.save(b, format="PNG")
        return b.getvalue()

    module.png_bytes = png
    refine = ModuleType("app.models.ocr_region_refinement")
    refine.refine_ocr_tokens = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "app.models.ocr_preprocessing", module)
    monkeypatch.setitem(sys.modules, "app.models.ocr_region_refinement", refine)
    service = ProductionOcrService.__new__(ProductionOcrService)
    service.settings = Settings(_env_file=None, production_ocr_enable_small_text_upscale=True)
    service._ocr = SimpleNamespace(
        predict_image=lambda im: [SimpleNamespace(bbox=(0, 0, im.width - 1, im.height - 1))]
    )
    image = Image.new("RGB", (200, 100), "white")
    capture = {}
    try:
        tokens = service._recognize_page(
            SimpleNamespace(image=image, content_detection=None), capture=capture
        )
        assert capture["size"] == (160, 80) and tokens[0].bbox == (0, 0, 159, 79)
        with Image.open(io.BytesIO(capture["bytes"])) as im:
            assert im.size == (160, 80)
    finally:
        image.close()


def test_ser_re_mrz_merge_does_not_guess_identity_from_name_and_birth():
    from app.schemas.production_extraction import PassportMrzPageResult

    base = MultiValueBusinessOutput(
        note=MultiValueBusinessNote(),
        applicants=[
            MultiValueBusinessApplicant(
                full_name=["A B"], date_of_birth=["2000-01-01"], passport_number=["P1"]
            )
        ],
    )
    mrz = PassportMrzPageResult(
        page_number=1,
        found=True,
        fields={
            "surname": "A",
            "given_names": "B",
            "birth_date": "2000-01-01",
            "document_number": "P2",
        },
    )
    mapper = BusinessCatalogMapper.from_settings(Settings(_env_file=None))
    result = build_multi_source_output(
        {}, [mrz], mapper, base_output=base, allow_name_birth_matching=False
    )
    assert len(result.applicants) == 2 and base.applicants[0].passport_number == ["P1"]


def test_default_llm_initialize_does_not_construct_kie(monkeypatch):
    class Student:
        device = "cpu"
        model_dir = Path("student")

        def __init__(self, settings):
            pass

        def warmup(self):
            pass

    def forbidden(*args, **kwargs):
        raise AssertionError("SER/RE must not load in LLM mode")

    monkeypatch.setattr("app.services.production_extraction._StudentRuntime", Student)
    monkeypatch.setattr("app.services.cpu_kie.CpuKieRuntime", forbidden)
    service = ProductionExtractionService(Settings(_env_file=None), None)
    try:
        service.initialize()
        assert service._kie is None and service._student is not None
    finally:
        service.close()


def test_ser_re_public_and_debug_contracts_hide_private_images(tmp_path):
    s = Settings(_env_file=None, cpu_extraction_engine="ser_re")
    app = create_production_app(s)
    service = app.state.production_extraction_service
    output = MultiValueBusinessOutput(
        note=MultiValueBusinessNote(),
        applicants=[MultiValueBusinessApplicant(full_name=["A B", "B A"], gender=["F"])],
    )
    service._ready = True
    service.readiness = lambda: SimpleNamespace(enabled=True, ready=True)
    result = SimpleNamespace(
        output=output,
        catalog_report=ProductionCatalogMappingReport(catalog_version="test"),
        warnings=["EXPERIMENTAL"],
        timings={"ser_ms": 1.0, "re_ms": 2.0},
        debug={"entities": []},
    )
    service._kie = SimpleNamespace(extract=lambda *args: result)
    seen = []

    class Client:
        def post(self, url, **kwargs):
            seen.append(kwargs["params"])
            response = ProductionOcrResponse(
                filename="unit.pdf",
                sha256=hashlib.sha256(b"%PDF-unit").hexdigest(),
                page_count=1,
                reconstructed_text="text",
                pages=[],
                kie_pages=[
                    KieOcrPage(
                        page_number=1,
                        page_type="NOTE",
                        width=1,
                        height=1,
                        image_base64="PRIVATE_IMAGE_BYTES",
                        image_sha256="fake",
                        tokens=[],
                    )
                ],
                timings=ProductionOcrTiming(
                    render_ms=0,
                    orientation_ms=0,
                    classification_ms=0,
                    ocr_ms=0,
                    reconstruction_ms=0,
                    total_ms=0,
                ),
            )
            return httpx.Response(200, json=response.model_dump())

    service._http_client = Client()
    client = TestClient(app)  # no lifespan/model preload for this unit fixture
    response = client.post(
        "/api/v1/document-extractions",
        files={"file": ("unit.pdf", b"%PDF-unit", "application/pdf")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["applicants"][0]["full_name"] == ["A B", "B A"]
    response = client.post(
        "/api/v1/document-extractions/debug",
        files={"file": ("unit.pdf", b"%PDF-unit", "application/pdf")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["engine"] == "ser_re"
    assert response.json()["extraction"]["applicants"][0]["full_name"] == ["A B", "B A"]
    assert response.json()["timings"]["ser_ms"] == 1 and "PRIVATE_IMAGE_BYTES" not in response.text
    assert seen == [{"include_kie_inputs": "true"}] * 2
    assert set(app.openapi()["paths"]) == {
        "/api/v1/document-extractions",
        "/api/v1/document-extractions/debug",
    }
