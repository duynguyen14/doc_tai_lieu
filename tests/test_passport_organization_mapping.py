import json
from pathlib import Path

import pytest
from app.services.kie_output import (
    build_grounded_output,
    build_output,
    merge_passport_into_grounded,
)
from app.services.passport_type_rules import PassportTypeRules

from app.schemas.production_extraction import (
    GroundedBusinessOutput,
    PassportMrzPageResult,
    ProductionCatalogMappingReport,
)
from app.services.business_catalog import BusinessCatalogMapper, decision_values
from app.services.multi_source_aggregation import build_multi_source_output


@pytest.fixture
def mapper():
    return BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))


@pytest.mark.parametrize(
    "code,issuer,expected",
    [
        ("PD", "USA", "1"),
        ("PP", "KOR", "3"),
        ("P<", "USA", "3"),
        ("PF", "VNM", "2"),
        ("PM", "KOR", "3"),
        ("PS", "KOR", "3"),
        ("PO", "CHN", "3"),
        ("PO", "SGP", "2"),
        ("PDVNM", None, "1"),
        ("P<USA", None, "3"),
        ("POCHN", None, "3"),
    ],
)
def test_full_document_code_and_issuer_rules(mapper, code, issuer, expected):
    d = mapper.map_decision("passport_type", code, issuing_country=issuer)
    assert (d.canonical_value, d.status) == (expected, "RULE")
    assert d.match_score is None  # a rule is not model confidence


@pytest.mark.parametrize("code", ["PE", "PU", "PR", "PT", "PL", "PX", "PM"])
def test_special_documents_never_become_ordinary_by_first_letter(mapper, code):
    d = mapper.map_decision("passport_type", code, issuing_country="USA")
    assert d.status == "UNMAPPED" and decision_values(d) == []


def test_country_is_issuer_not_nationality_and_missing_country_stays_uncertain(mapper):
    assert (
        mapper.map_passport_fields(
            {"document_code": "PO", "issuing_country": "SGP", "nationality": "CHN"}
        ).canonical_value
        == "2"
    )
    d = mapper.map_passport_fields({"document_code": "PO", "nationality": "CHN"})
    assert d.status == "AMBIGUOUS" and set(decision_values(d)) == {"2", "3"}
    assert mapper.map_decision("passport_type", "POCHN", issuing_country="SGP").status == "UNMAPPED"
    assert mapper.map_decision("passport_type", "PO", issuing_country="China").status == "UNMAPPED"
    assert mapper.map_decision("passport_type", "PF").status == "AMBIGUOUS"


def test_legacy_service_and_modern_special_code_are_not_silently_conflated(mapper):
    assert (
        mapper.map_decision(
            "passport_type", "PS", issuing_country="FRA", issue_date="2024-01-01"
        ).canonical_value
        == "2"
    )
    assert (
        mapper.map_decision(
            "passport_type", "PS", issuing_country="FRA", issue_date="2026-02-01"
        ).status
        == "UNMAPPED"
    )
    assert mapper.map_decision("passport_type", "PS", issuing_country="FRA").status == "AMBIGUOUS"


def test_rules_really_load_from_json_and_validate_inputs(tmp_path):
    source = Path("config/passport_type_rules.v1.json")
    p = json.loads(source.read_text(encoding="utf-8"))
    next(r for r in p["rules"] if r["id"] == "china-po-legacy-business-category")["canonical"] = "2"
    target = tmp_path / "rules.json"
    target.write_text(json.dumps(p), encoding="utf-8")
    assert PassportTypeRules(target).resolve("POCHN")["canonical"] == "2"
    p["rules"][0]["canonical"] = "4"
    target.write_text(json.dumps(p), encoding="utf-8")
    with pytest.raises(ValueError):
        PassportTypeRules(target)


def test_passport_words_are_not_misread_as_mrz_country_prefix(mapper):
    assert mapper.map_decision("passport_type", "Passeport diplomatique").canonical_value == "1"
    assert mapper.map_decision("passport_type", "Passeport de service").canonical_value == "2"
    assert (
        mapper.map_decision("passport_type", "PDVNMNGUYEN<<VAN<TEST<<<<<<<<<<<<<<").canonical_value
        == "1"
    )


def test_form_mapping_keeps_ambiguous_codes_instead_of_dropping_them(mapper):
    from app.services.multi_source_aggregation import normalize_visa_form_field

    assert normalize_visa_form_field("passport_type", "PO", mapper) == ["2", "3"]


@pytest.mark.parametrize(
    "raw,code",
    [
        ("Embassy of Japann", "DNB1"),
        ("Embassy of Jappann in Hanoi", "DNB1"),
        ("ĐSQ Nhật Bản", "DNB1"),
        ("British Embassy Hanoi", "DAB"),
        ("Embassy of China", "DTQU"),
        ("Embassy of Iran", "DIRN1"),
        ("Embassy of Iraq", "DIRC"),
        ("Consulate General of Russia in Da Nang", "TNGD"),
        ("Consulate General of the Russian Federation in Ho Chi Minh City", "TNGH"),
    ],
)
def test_organization_alias_fuzzy_country_kind_and_city(mapper, raw, code):
    assert mapper.map_decision("sender_organization", raw).canonical_value == code


@pytest.mark.parametrize(
    "raw,codes",
    [
        ("Embassy of Korea", {"ERK", "DHQ1"}),
        ("Embassy of Chile", {"CHILE", "DCL1"}),
        ("Consulate General of the Russian Federation", {"TNGH", "TNGD"}),
        ("Embassy of the Republic of Azerbaijan to Vietnam", {"KAD", "DADE"}),
    ],
)
def test_duplicate_catalog_names_return_all_codes(mapper, raw, codes):
    d = mapper.map_decision("sender_organization", raw)
    assert d.status == "AMBIGUOUS" and d.canonical_value is None
    assert set(decision_values(d)) == codes


@pytest.mark.parametrize(
    "raw",
    [
        "Embassy",
        "Unknown Embassy",
        "British Embassy in Da Nang",
        "Consulate General of Russia in Hanoi",
    ],
)
def test_shared_boilerplate_or_conflicting_location_is_not_enough(mapper, raw):
    assert mapper.map_decision("sender_organization", raw).canonical_value is None


def test_provided_catalog_codes_and_names_are_lossless(mapper):
    p = json.loads(Path("config/sender_organizations.v1.json").read_text(encoding="utf-8"))
    assert len(p["items"]) == 224
    assert len({i["canonical"] for i in p["items"]}) == 224
    assert mapper._catalogs["sender_organization"].canonical_values == {
        i["canonical"] for i in p["items"]
    }
    for item in p["items"]:
        assert item["name"] in item["aliases"]
        assert item["name_en"] is None or item["name_en"] in item["aliases"]
        assert not {"Ma_1", "Ma_2", "Phan_Loai"} & item.keys()


def test_observed_ifc_sender_variants_share_existing_official_code(mapper):
    for raw in (
        "IFC International Finance Corporation",
        "International Finance Corporation Resident Mission in Vietnam (IFC)",
        "The International Finance Corporation Resident Mission in Vietnam",
    ):
        assert mapper.map_decision("sender_organization", raw).canonical_value == "IFC"


def test_mrz_ambiguity_keeps_same_options_order_raw_text_and_confidence(mapper):
    mrz = PassportMrzPageResult(
        page_number=1,
        found=True,
        checksum_pass=True,
        detector_confidence=0.92,
        average_ocr_confidence=0.87,
        fields={
            "document_code": "PO",
            "surname": "DOE",
            "given_names": "JANE",
            "document_number": "AB1234567",
            "nationality": "USA",
        },
    )
    normal = build_multi_source_output({"n": {}, "a": []}, [mrz], mapper)
    grounded = merge_passport_into_grounded(GroundedBusinessOutput(note={}), [mrz], mapper)
    assert normal.applicants[0].passport_type == ["2", "3"]
    assert [i.value for i in grounded.applicants[0].passport_type] == ["2", "3"]
    assert all(
        i.raw_text == "PO" and i.confidence_score == 0.87
        for i in grounded.applicants[0].passport_type
    )
    assert any("PASSPORT_TYPE_AMBIGUOUS" in warning for warning in grounded.warnings)


def test_llm_catalog_report_preserves_ambiguous_options(mapper):
    mapped, decisions = mapper.map_student_target(
        {"n": {"snd": "Embassy of Korea"}, "a": [{"pt": "PO"}]}
    )
    report = ProductionCatalogMappingReport(
        catalog_version=mapper.version, entries=[d.as_dict() for d in decisions]
    )
    normal = build_multi_source_output(mapped, [], mapper, catalog_mapping=report)
    assert set(normal.note.sender_organization) == {"ERK", "DHQ1"}
    assert normal.applicants[0].passport_type == ["2", "3"]


def test_sender_codes_do_not_modify_passport_authority_or_confidence(mapper):
    raw = "Embassy of Korea"
    record = {
        "input": {
            "pages": [
                {
                    "page_id": "page1",
                    "case_page_order": 1,
                    "ocr_image": {"width": 1000, "height": 1000},
                    "tokens": [
                        {
                            "ocr_review_token_id": "t1",
                            "text": raw,
                            "bbox": [10, 20, 80, 30],
                            "confidence": 0.86,
                        }
                    ],
                }
            ]
        },
        "annotation": {
            "subjects": [
                {"subject_id": "case", "kind": "CASE"},
                {"subject_id": "p1", "kind": "APPLICANT"},
            ],
            "entities": [
                {
                    "entity_id": "e1",
                    "labels": ["SENDER_ORGANIZATION"],
                    "confidence": 0.94,
                    "text_spans": [{"text": raw}],
                    "ocr_spans": [
                        {
                            "page_id": "page1",
                            "ocr_review_token_id": "t1",
                            "start": 0,
                            "end": len(raw),
                        }
                    ],
                },
                {
                    "entity_id": "e2",
                    "labels": ["PASSPORT_ISSUING_AUTHORITY"],
                    "text_spans": [{"text": "DIP DHAKA"}],
                },
            ],
        },
    }
    relations = [
        {
            "subject_id": "case",
            "entity_id": "e1",
            "field_key": "note.sender_organization",
            "decision": "LINK",
            "score": 0.9,
            "source": "model",
        },
        {
            "subject_id": "p1",
            "entity_id": "e2",
            "field_key": "applicant.passport_issuing_authority",
            "decision": "LINK",
        },
    ]
    normal, _, warnings = build_output(record, relations, mapper)
    grounded = build_grounded_output(record, relations, mapper)
    assert set(normal.note.sender_organization) == {"ERK", "DHQ1"}
    assert normal.applicants[0].passport_issuing_authority == ["DIP DHAKA"]
    assert set(i.value for i in grounded.note.sender_organization) == {"ERK", "DHQ1"}
    assert len({i.confidence_score for i in grounded.note.sender_organization}) == 1
    assert all(
        i.raw_text == raw and i.bbox == [10, 20, 80, 30] for i in grounded.note.sender_organization
    )
    assert any("AMBIGUOUS" in warning for warning in warnings)
