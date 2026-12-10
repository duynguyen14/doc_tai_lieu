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
    # Passport (MRZ) now has highest priority ahead of Note for identity & passport fields
    assert applicant.full_name == [
        "DE HAAN THERESSA JOANNE",
        "THERESSSA JOANNE DE HAAN",
    ]
    assert applicant.gender == ["F"]
    assert applicant.nationality == ["CAN"]
    assert applicant.passport_type == ["P"]
    assert applicant.number_of_entries == ["MULTIPLE"]
    assert applicant.passport_expiration == ["2027-12-16", "2027-12-15"]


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


def test_three_source_priority_order_passport_note_and_visa_form() -> None:
    from app.schemas.production_extraction import (
        GroundedBusinessApplicant,
        GroundedBusinessNote,
        GroundedBusinessOutput,
        GroundedFieldValue,
    )
    from app.schemas.visa_form_reading import VisaFormFieldReading, VisaFormPageReading
    from app.services.kie_output import merge_passport_into_grounded

    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    # Note values
    note_target = {
        "n": {"no": "0635/26", "snd": "Embassy of USA", "rt": None},
        "a": [
            {
                "nm": "CIARA SARAH NOTE",
                "dob": "21/08/1988",
                "sex": "F",
                "nat": "USA",
                "pp": "X00104975",
                "pt": "P",
                "pid": None,
                "pex": "11/03/2029",
                "vt": "NG4",
                "ne": "1",
                "in": "10/08/2026",
                "out": "10/08/2027",
            }
        ],
    }
    # Passport MRZ values
    mrz = PassportMrzPageResult(
        page_number=15,
        found=True,
        checksum_pass=True,
        mrz_bbox=[100, 1800, 1500, 2100],
        page_width=1654,
        page_height=2339,
        fields={
            "document_code": "P<",
            "surname": "RICHARDS",
            "given_names": "CIARA SARAH",
            "document_number": "X00104975",
            "nationality": "USA",
            "birth_date": "1988-08-21",
            "sex": "F",
            "expiry_date": "2029-03-11",
        },
    )
    # Visa Application Form values
    visa_form = VisaFormPageReading(
        page_number=14,
        page_width=1654,
        page_height=2339,
        fields=[
            VisaFormFieldReading(field_code="full_name", bbox=[100, 100, 400, 140], crop_bbox=[92, 92, 408, 148], detector_confidence=0.95, raw_text="CIARA FORM"),
            VisaFormFieldReading(field_code="passport_number", bbox=[500, 100, 700, 140], crop_bbox=[492, 92, 708, 148], detector_confidence=0.95, raw_text="X00104975"),
            VisaFormFieldReading(field_code="number_of_entries", bbox=[500, 200, 700, 240], crop_bbox=[492, 192, 708, 248], detector_confidence=0.92, raw_text="Multiple"),
            VisaFormFieldReading(field_code="entry_date", bbox=[500, 250, 700, 290], crop_bbox=[492, 242, 708, 298], detector_confidence=0.92, raw_text="15/08/2026"),
            VisaFormFieldReading(field_code="collection_place", bbox=[500, 350, 800, 390], crop_bbox=[492, 342, 808, 398], detector_confidence=0.91, raw_text="Embassy of Vietnam in Washington DC"),
        ],
    )

    out = build_multi_source_output(
        note_target, [mrz], mapper, visa_form_results=[visa_form], format_dates_dmy=True
    )
    assert len(out.applicants) == 1
    app = out.applicants[0]
    # Group 2 (Identity & Passport): Passport -> Note -> Visa Form
    assert app.full_name == ["RICHARDS CIARA SARAH", "CIARA SARAH NOTE", "CIARA FORM"]
    assert app.passport_number == ["X00104975"]
    # Group 3 (Visa Request): Visa Form -> Note
    assert app.number_of_entries == ["2", "1"]
    assert app.entry_date == ["15/08/2026", "10/08/2026"]
    assert app.proposed_place_of_visa_collection == ["Embassy of Vietnam in Washington DC"]

    # Same priority order in Grounded output (+ YOLO bbox on visa form fields)
    base_grounded = GroundedBusinessOutput(
        note=GroundedBusinessNote(),
        applicants=[
            GroundedBusinessApplicant(
                full_name=[GroundedFieldValue(value="CIARA SARAH NOTE", raw_text="Ciara Sarah Note", page=9, bbox=[10, 10, 100, 30])],
                passport_number=[GroundedFieldValue(value="X00104975", raw_text="X00104975", page=9, bbox=[10, 50, 100, 70])],
                entry_date=[GroundedFieldValue(value="10/08/2026", raw_text="10/08/2026", page=9, bbox=[10, 90, 100, 110])],
            )
        ],
    )
    merged_g = merge_passport_into_grounded(
        base_grounded, [mrz], mapper, visa_form_results=[visa_form], format_dates_dmy=True, pad_x=10, pad_y=8
    )
    gapp = merged_g.applicants[0]
    assert [x.value for x in gapp.full_name] == ["RICHARDS CIARA SARAH", "CIARA SARAH NOTE", "CIARA FORM"]
    assert gapp.full_name[0].page == 15
    assert gapp.full_name[0].bbox == [90, 1792, 1510, 2108]  # Passport MRZ bbox (padded)
    assert gapp.full_name[0].page_width == 1654 and gapp.full_name[0].page_height == 2339
    assert gapp.passport_number[0].page == 15 and gapp.passport_number[0].bbox == [90, 1792, 1510, 2108]
    assert gapp.full_name[1].page == 9  # Note second
    assert gapp.full_name[2].page == 14 and gapp.full_name[2].bbox == [90, 92, 410, 148]  # Visa Form third (padded)
    assert [x.value for x in gapp.entry_date] == ["15/08/2026", "10/08/2026"]
    assert gapp.entry_date[0].page == 14 and gapp.entry_date[0].bbox == [490, 242, 710, 298]  # Visa Form first!
    assert gapp.entry_date[1].page == 9  # Note second!


def test_visa_form_merges_by_name_and_dob_when_passport_has_one_char_ocr_typo() -> None:
    from app.schemas.visa_form_reading import VisaFormFieldReading, VisaFormPageReading

    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    mrz = PassportMrzPageResult(
        page_number=23,
        found=True,
        checksum_pass=True,
        fields={
            "document_code": "P<",
            "surname": "GALLEGOS",
            "given_names": "OLIVIA LUCIA",
            "document_number": "X00102996",
            "nationality": "USA",
            "birth_date": "2024-01-09",
            "sex": "F",
            "expiry_date": "2029-02-25",
        },
    )
    visa_form = VisaFormPageReading(
        page_number=22,
        page_width=1654,
        page_height=2339,
        fields=[
            VisaFormFieldReading(field_code="full_name", bbox=[100, 100, 400, 140], crop_bbox=[92, 92, 408, 148], detector_confidence=0.95, raw_text="OLIVIA LUCIA GALLEGOS 3"),
            VisaFormFieldReading(field_code="date_of_birth", bbox=[100, 150, 300, 180], crop_bbox=[92, 142, 308, 188], detector_confidence=0.95, raw_text="09/01/2024"),
            VisaFormFieldReading(field_code="passport_number", bbox=[500, 100, 700, 140], crop_bbox=[492, 92, 708, 148], detector_confidence=0.95, raw_text="X001029996"),
            VisaFormFieldReading(field_code="entry_date", bbox=[500, 250, 700, 290], crop_bbox=[492, 242, 708, 298], detector_confidence=0.92, raw_text="10/08/2026"),
        ],
    )
    out = build_multi_source_output(
        {"n": {}, "a": []}, [mrz], mapper, visa_form_results=[visa_form], format_dates_dmy=True, allow_name_birth_matching=False
    )
    assert len(out.applicants) == 1
    assert out.applicants[0].passport_number == ["X00102996", "X001029996"]
    assert out.applicants[0].entry_date == ["10/08/2026"]
    assert "OLIVIA LUCIA GALLEGOS" in out.applicants[0].full_name


def test_visa_form_recovers_ctc_stuttered_date_year_and_fuzzy_entries() -> None:
    from app.services.multi_source_aggregation import normalize_visa_form_field

    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))

    assert normalize_visa_form_field("exit_date", "10/08/20028", mapper) == ["10/08/2028"]
    assert normalize_visa_form_field("entry_date", "10/08/20026", mapper) == ["10/08/2026"]
    assert normalize_visa_form_field("exit_date", "15/02/20228", mapper) == ["15/02/2028"]
    # Invalid 5-digit year without a unique valid collapse must stay empty
    assert normalize_visa_form_field("exit_date", "10/08/99999", mapper) == []
    assert normalize_visa_form_field("number_of_entries", "Mulultiplee", mapper) == ["2"]
    assert normalize_visa_form_field("number_of_entries", "Mulultiple", mapper) == ["2"]
    assert normalize_visa_form_field("number_of_entries", "Single", mapper) == ["1"]

