from pathlib import Path
from types import SimpleNamespace

import pytest
from app.services.field_confidence import entity_confidence, minimum_score
from app.services.kie_output import (
    build_grounded_output,
    build_output,
    merge_passport_into_grounded,
)
from app.services.scored_output import scored_output
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.production_main import create_production_app
from app.schemas.production_extraction import (
    GroundedBusinessApplicant,
    GroundedBusinessNote,
    GroundedBusinessOutput,
    GroundedFieldValue,
    MultiValueBusinessApplicant,
    MultiValueBusinessNote,
    MultiValueBusinessOutput,
    PassportMrzPageResult,
    ProductionExtractionResponse,
    ProductionTiming,
)
from app.schemas.visa_form_reading import VisaFormFieldReading, VisaFormPageReading, VisaFormToken
from app.services.business_catalog import BusinessCatalogMapper


@pytest.mark.parametrize(
    "scores,expected",
    [
        ((0.98, 0.96, 0.62), 0.62),
        ((0, 0.9), 0),
        ((None, 0.9), None),
        ((float("nan"), 0.9), None),
        ((1.1, 0.9), None),
        ((True, 0.9), None),
        ((), None),
    ],
)
def test_min_requires_real_finite_scores(scores, expected):
    assert minimum_score(*scores) == expected


def fixture_record():
    entities = []
    tokens = []
    relations = []
    for index, (value, ocr, ser, link) in enumerate(
        [("AA111111", 0.98, 0.96, 0.62), ("BB222222", 0.55, 0.99, 0.91)]
    ):
        eid, tid = f"e{index}", f"t{index}"
        tokens.append(
            {
                "ocr_review_token_id": tid,
                "text": value,
                "bbox": [10, 10 + index * 30, 100, 30 + index * 30],
                "confidence": ocr,
            }
        )
        entities.append(
            {
                "entity_id": eid,
                "labels": ["PASSPORT_NUMBER"],
                "text_spans": [{"text": value}],
                "ocr_spans": [
                    {"page_id": "page_1", "ocr_review_token_id": tid, "start": 0, "end": len(value)}
                ],
                "confidence": ser,
            }
        )
        relations.append(
            {
                "subject_id": "person1",
                "entity_id": eid,
                "field_key": "applicant.passport_number",
                "decision": "LINK",
                "evidence": "POINTER_2D",
                "score": link,
                "role_confidence": 0.87,
            }
        )
    record = {
        "input": {
            "pages": [
                {
                    "page_id": "page_1",
                    "case_page_order": 1,
                    "ocr_image": {"width": 1000, "height": 1000},
                    "tokens": tokens,
                }
            ]
        },
        "annotation": {
            "subjects": [{"subject_id": "person1", "kind": "APPLICANT"}],
            "entities": entities,
        },
    }
    return record, relations


def test_grounded_scores_keep_every_option_and_coordinate():
    record, relations = fixture_record()
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    base, _, _ = build_output(record, relations, mapper)
    grounded = build_grounded_output(record, relations, mapper)
    items = grounded.applicants[0].passport_number
    assert [(item.value, item.confidence_score) for item in items] == [
        ("AA111111", 0.62),
        ("BB222222", 0.55),
    ]
    assert items[0].bbox == [10, 10, 100, 30]
    projected = scored_output(base, grounded)
    assert [item.model_dump() for item in projected.applicants[0].passport_number] == [
        {"value": "AA111111", "confidence_score": 0.62},
        {"value": "BB222222", "confidence_score": 0.55},
    ]


def test_rule_one_is_not_model_certainty_and_missing_ocr_does_not_become_one():
    record, relations = fixture_record()
    ent = record["annotation"]["entities"][0]
    scores = {("page_1", "t0"): 0.8}
    rel = dict(relations[0], evidence="SOURCE_IDENTITY_RECORD", score=1.0)
    assert entity_confidence(ent, rel, scores) == 0.8
    assert entity_confidence(ent, rel, {}) is None
    assert entity_confidence(ent, dict(rel, evidence="RE_MODEL", score=None), scores) is None
    assert entity_confidence(ent, dict(rel, evidence="MODEL_IDENTITY_PAIR"), scores) is None


def test_duplicate_value_keeps_existing_source_not_score_winner():
    record, relations = fixture_record()
    record["annotation"]["entities"][1]["text_spans"][0]["text"] = "AA111111"
    record["input"]["pages"][0]["tokens"][1]["confidence"] = 0.1
    grounded = build_grounded_output(record, relations, None)
    assert len(grounded.applicants[0].passport_number) == 1
    assert grounded.applicants[0].passport_number[0].confidence_score == 0.62
    assert grounded.applicants[0].passport_number[0].bbox == [10, 10, 100, 30]


def test_person_alignment_does_not_take_confidence_by_array_index():
    base = MultiValueBusinessOutput(
        note=MultiValueBusinessNote(),
        applicants=[
            MultiValueBusinessApplicant(full_name=["JANE DOE"], passport_number=["AA111111"]),
            MultiValueBusinessApplicant(full_name=["JOHN DOE"], passport_number=["BB222222"]),
        ],
    )
    grounded = GroundedBusinessOutput(
        note=GroundedBusinessNote(),
        applicants=[
            GroundedBusinessApplicant(
                full_name=[GroundedFieldValue(value="JOHN DOE", confidence_score=0.4)],
                passport_number=[GroundedFieldValue(value="BB222222", confidence_score=0.5)],
            ),
            GroundedBusinessApplicant(
                full_name=[GroundedFieldValue(value="JANE DOE", confidence_score=0.8)],
                passport_number=[GroundedFieldValue(value="AA111111", confidence_score=0.9)],
            ),
        ],
    )
    result = scored_output(base, grounded)
    assert result.applicants[0].full_name[0].confidence_score == 0.8
    assert result.applicants[1].full_name[0].confidence_score == 0.4
    grounded.applicants[1].passport_number[0].value = "CC333333"
    assert scored_output(base, grounded).applicants[0].full_name[0].confidence_score is None


def test_mrz_and_form_use_min_models_keep_priority_and_options():
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    original = GroundedBusinessOutput(
        note=GroundedBusinessNote(),
        applicants=[
            GroundedBusinessApplicant(
                full_name=[GroundedFieldValue(value="JANE DOE", confidence_score=0.2)],
                passport_number=[GroundedFieldValue(value="AA111111", confidence_score=0.2)],
            )
        ],
    )
    mrz = PassportMrzPageResult(
        page_number=2,
        found=True,
        checksum_pass=True,
        confidence=0.999,
        detector_confidence=0.83,
        average_ocr_confidence=0.97,
        fields={"document_number": "AA111111", "surname": "DOE", "given_names": "JANE"},
    )
    form = VisaFormPageReading(
        page_number=3,
        fields=[
            VisaFormFieldReading(
                field_code="passport_number",
                raw_text="AA111111",
                bbox=[1, 1, 10, 10],
                crop_bbox=[0, 0, 11, 11],
                detector_confidence=0.99,
                tokens=[VisaFormToken(text="AA111111", confidence=0.99, bbox=[1, 1, 10, 10])],
            ),
            VisaFormFieldReading(
                field_code="entry_date",
                raw_text="20/12/2026",
                bbox=[1, 20, 10, 30],
                crop_bbox=[0, 19, 11, 31],
                detector_confidence=0.91,
                tokens=[VisaFormToken(text="20/12/2026", confidence=0.6, bbox=[1, 20, 10, 30])],
            ),
        ],
    )
    merged = merge_passport_into_grounded(original, [mrz], mapper, visa_form_results=[form])
    assert len(merged.applicants) == 1
    assert merged.applicants[0].passport_number[0].confidence_score == 0.83
    assert merged.applicants[0].entry_date[0].confidence_score == 0.6
    assert original.applicants[0].passport_number[0].confidence_score == 0.2


def test_both_public_apis_expose_same_scores_and_keep_options(monkeypatch):
    record, relations = fixture_record()
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    base, _, _ = build_output(record, relations, mapper)
    grounded = build_grounded_output(record, relations, mapper)
    result = ProductionExtractionResponse(
        request_id="unit",
        filename="unit.pdf",
        sha256="unit",
        page_count=1,
        extraction=base,
        multi_source_output=base,
        grounded_output=grounded,
        compact_model_output={},
        pages=[],
        timings=ProductionTiming(
            render_ms=0,
            orientation_ms=0,
            classification_ms=0,
            ocr_ms=0,
            reconstruction_ms=0,
            extraction_ms=0,
            total_ms=0,
        ),
    )
    app = create_production_app(Settings(_env_file=None, production_api_key="unit-key"))
    service = app.state.production_extraction_service
    monkeypatch.setattr(service, "readiness", lambda: SimpleNamespace(enabled=True, ready=True))
    monkeypatch.setattr(service, "extract", lambda **_: result)
    client = TestClient(app)
    args = {
        "headers": {"X-API-Key": "unit-key"},
        "files": {"file": ("unit.pdf", b"%PDF-unit", "application/pdf")},
    }
    normal = client.post("/api/v1/document-extractions", **args)
    spatial = client.post("/api/v1/document-extractions/grounded", **args)
    assert normal.status_code == spatial.status_code == 200
    a = normal.json()["applicants"][0]["passport_number"]
    b = spatial.json()["applicants"][0]["passport_number"]
    assert a == [{key: item[key] for key in ("value", "confidence_score")} for item in b]
    assert all("bbox" not in item for item in a) and b[0]["bbox"] == [10, 10, 100, 30]
