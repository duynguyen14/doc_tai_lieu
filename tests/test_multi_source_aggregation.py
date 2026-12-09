from pathlib import Path

from app.schemas.production_extraction import PassportMrzPageResult
from app.services.business_catalog import BusinessCatalogMapper
from app.services.multi_source_aggregation import build_multi_source_output


def test_passport_values_merge_by_exact_passport_and_are_catalog_codes() -> None:
    mapper = BusinessCatalogMapper.from_path(
        Path("config/business_catalog.v1.json")
    )
    target = {
        "n": {"no": "HANOI-6582", "snd": "Embassy of Canada", "rt": "CAP_MOI"},
        "a": [
            {
                "nm": "THERESSSA JOANNE DE HAAN",
                "dob": "1971-03-05",
                "sex": "F",
                "nat": "CAN",
                "pp": "DG411813",
                "pt": None,
                "pid": "2022-12-15",
                "pex": "2027-12-15",
                "vt": None,
                "ne": "MULTIPLE",
                "in": "2026-10-05",
                "out": "2026-10-09",
            }
        ],
    }
    result = PassportMrzPageResult(
        page_number=2,
        found=True,
        fields={
            "document_code": "P<",
            "surname": "DE HAAN",
            "given_names": "THERESSA JOANNE",
            "document_number": "DG411813",
            "nationality": "CAN",
            "birth_date": "1971-03-05",
            "sex": "Female",
            "expiry_date": "2027-12-16",
        },
    )

    output = build_multi_source_output(target, [result], mapper)

    assert output.note.note_number == ["HANOI-6582"]
    assert len(output.applicants) == 1
    applicant = output.applicants[0]
    assert applicant.full_name == [
        "THERESSSA JOANNE DE HAAN",
        "DE HAAN THERESSA JOANNE",
    ]
    assert applicant.gender == ["F"]
    assert applicant.nationality == ["CAN"]
    assert applicant.passport_type == ["P"]
    assert applicant.number_of_entries == ["MULTIPLE"]
    assert applicant.passport_expiration == ["2027-12-15", "2027-12-16"]


def test_unmatched_passport_is_returned_as_another_applicant_option() -> None:
    mapper = BusinessCatalogMapper.from_path(
        Path("config/business_catalog.v1.json")
    )
    target = {"n": {}, "a": []}
    result = PassportMrzPageResult(
        page_number=1,
        found=True,
        fields={
            "document_code": "P<",
            "surname": "DOE",
            "given_names": "JANE",
            "document_number": "AB1234567",
            "nationality": "USA",
            "birth_date": "1990-01-02",
            "sex": "F",
            "expiry_date": "2030-01-02",
        },
    )

    output = build_multi_source_output(target, [result], mapper)

    assert len(output.applicants) == 1
    assert output.applicants[0].passport_number == ["AB1234567"]
    assert output.applicants[0].nationality == ["USA"]


def test_failed_icao_checksum_mrz_garbage_is_rejected() -> None:
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    target = {"n": {}, "a": []}
    garbage = PassportMrzPageResult(
        page_number=12,
        found=True,
        checksum_pass=False,
        fields={
            "document_code": "X5",
            "surname": "0XIQICXCIQIIS0XIIIC37IS2QI3I1IIC2XIIS",
            "given_names": None,
            "document_number": "3IIDI0IXI",
            "nationality": "IIC",
            "birth_date": None,
            "sex": "0",
            "expiry_date": None,
        },
        checks=[
            {"name": "document_number", "expected": "1", "actual": "Q", "passed": False},
            {"name": "birth_date", "expected": "9", "actual": "T", "passed": False},
            {"name": "expiry_date", "expected": "5", "actual": "I", "passed": False},
            {"name": "composite", "expected": "8", "actual": "<", "passed": False},
        ],
    )
    output = build_multi_source_output(target, [garbage], mapper)
    assert output.applicants == []


def test_fuzzy_name_token_merge_handles_one_char_ocr_typo() -> None:
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    target = {
        "n": {},
        "a": [{"nm": "ARTUROS GALLEGOS", "sex": "M"}],
    }
    valid_pp = PassportMrzPageResult(
        page_number=17,
        found=True,
        checksum_pass=True,
        fields={
            "document_code": "P<",
            "surname": "GALLEGOS",
            "given_names": "ARTURO",
            "document_number": "X00169333",
            "nationality": "USA",
            "birth_date": "1980-07-17",
            "sex": "M",
            "expiry_date": "2031-04-01",
        },
    )
    output = build_multi_source_output(target, [valid_pp], mapper)
    assert len(output.applicants) == 1
    assert output.applicants[0].passport_number == ["X00169333"]
    assert "ARTUROS GALLEGOS" in output.applicants[0].full_name
    assert "GALLEGOS ARTURO" in output.applicants[0].full_name


def test_grounded_select_distinct_keeps_first_bbox_only() -> None:
    from app.services.kie_output import build_grounded_output, build_output

    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    record = {
        "input": {
            "pages": [
                {
                    "page_id": "page_1",
                    "case_page_order": 1,
                    "ocr_image": {"width": 1000, "height": 1000},
                    "tokens": [
                        {"ocr_review_token_id": "t1", "text": "Mrs.", "bbox": [10, 20, 50, 40]},
                        {"ocr_review_token_id": "t2", "text": "Her", "bbox": [10, 120, 50, 140]},
                        {"ocr_review_token_id": "t3", "text": "Bà", "bbox": [10, 220, 50, 240]},
                        {"ocr_review_token_id": "t4", "text": "Embassy of USA", "bbox": [100, 10, 300, 30]},
                        {"ocr_review_token_id": "t5", "text": "Embassy of USA,", "bbox": [100, 510, 300, 530]},
                    ],
                }
            ]
        },
        "annotation": {
            "subjects": [
                {"subject_id": "case_1", "kind": "CASE", "anchor_entity_ids": []},
                {"subject_id": "p1", "kind": "APPLICANT", "anchor_entity_ids": []},
            ],
            "entities": [
                {"entity_id": "e1", "labels": ["GENDER"], "text_spans": [{"text": "Mrs."}], "ocr_spans": [{"page_id": "page_1", "ocr_review_token_id": "t1", "start": 0, "end": 4}]},
                {"entity_id": "e2", "labels": ["GENDER"], "text_spans": [{"text": "Her"}], "ocr_spans": [{"page_id": "page_1", "ocr_review_token_id": "t2", "start": 0, "end": 3}]},
                {"entity_id": "e3", "labels": ["GENDER"], "text_spans": [{"text": "Bà"}], "ocr_spans": [{"page_id": "page_1", "ocr_review_token_id": "t3", "start": 0, "end": 2}]},
                {"entity_id": "e4", "labels": ["SENDER_ORGANIZATION"], "text_spans": [{"text": "Embassy of USA"}], "ocr_spans": [{"page_id": "page_1", "ocr_review_token_id": "t4", "start": 0, "end": 14}]},
                {"entity_id": "e5", "labels": ["SENDER_ORGANIZATION"], "text_spans": [{"text": "Embassy of USA,"}], "ocr_spans": [{"page_id": "page_1", "ocr_review_token_id": "t5", "start": 0, "end": 15}]},
            ],
        },
    }
    relations = [
        {"subject_id": "p1", "subject_kind": "APPLICANT", "entity_id": "e1", "field_key": "applicant.gender", "decision": "LINK"},
        {"subject_id": "p1", "subject_kind": "APPLICANT", "entity_id": "e2", "field_key": "applicant.gender", "decision": "LINK"},
        {"subject_id": "p1", "subject_kind": "APPLICANT", "entity_id": "e3", "field_key": "applicant.gender", "decision": "LINK"},
        {"subject_id": "case_1", "subject_kind": "CASE", "entity_id": "e4", "field_key": "note.sender_organization", "decision": "LINK"},
        {"subject_id": "case_1", "subject_kind": "CASE", "entity_id": "e5", "field_key": "note.sender_organization", "decision": "LINK"},
    ]
    out, _, _ = build_output(record, relations, mapper)
    assert out.applicants[0].gender == ["F"]
    assert out.note.sender_organization == ["Embassy of USA"]

    grounded = build_grounded_output(record, relations, mapper)
    assert len(grounded.applicants[0].gender) == 1
    assert grounded.applicants[0].gender[0].value == "F"
    assert grounded.applicants[0].gender[0].bbox == [10, 20, 50, 40]
    assert len(grounded.note.sender_organization) == 1
    assert grounded.note.sender_organization[0].bbox == [100, 10, 300, 30]

    # With configurable padding + edge clamping
    padded = build_grounded_output(record, relations, mapper, pad_x=15, pad_y=12)
    assert padded.applicants[0].gender[0].bbox == [0, 8, 65, 52]
    assert padded.note.sender_organization[0].bbox == [85, 0, 315, 42]
