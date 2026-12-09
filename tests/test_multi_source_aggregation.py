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
