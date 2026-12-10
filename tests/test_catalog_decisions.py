import json
from pathlib import Path

from app.services.business_catalog import BusinessCatalogMapper


def test_format_never_authorizes_a_code_outside_the_catalog():
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    assert mapper.map_value("visa_type", "NG999") == (None, "UNMAPPED")
    assert mapper.map_value("visa_type", "NG5A") == (None, "UNMAPPED")
    assert mapper.map_value("visa_type", "NG 3") == ("NG3", "PATTERN")


def test_fuzzy_runner_up_below_threshold_still_blocks_unsafe_winner(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "version": "test",
                "catalogs": {
                    "nationality": {
                        "items": [
                            {"canonical": "A", "aliases": ["abcdefghijk"]},
                            {"canonical": "B", "aliases": ["abcdefgh"]},
                        ],
                        "fuzzy": {
                            "enabled": True,
                            "threshold": 90,
                            "min_margin": 8,
                            "min_length": 4,
                        },
                    }
                },
            }
        )
    )
    mapper = BusinessCatalogMapper.from_path(path)
    d = mapper.map_decision("nationality", "abcdefghij")
    assert d.status == "AMBIGUOUS" and d.canonical_value is None
    assert {c["code"] for c in d.candidates} == {"A", "B"}
    assert 88 < d.second_best_score < 90


def test_alias_expansion_keeps_existing_code_sets_and_raw_unknowns_out():
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    assert mapper.map_decision("passport_type", "Diplomatic passport").canonical_value == "1"
    assert mapper.map_decision("passport_type", "Official passport").canonical_value == "2"
    assert mapper.map_decision("sender_organization", "Unknown Embassy").canonical_value is None
    assert mapper.map_decision("request_type_code", "Unknown Type").canonical_value is None
    assert len(mapper._catalogs["nationality"].canonical_values) == 285


def test_case_sensitive_codes_are_not_fuzzed_into_localized_aliases():
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    assert mapper.map_value("nationality", "NGA") == ("NGA", "EXACT")
    assert mapper.map_value("nationality", "Nga") == ("RUS", "ALIAS")


def test_observed_official_passport_phrase_and_ambiguous_uk_codes():
    mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    assert mapper.map_value("passport_type", "Hộ chiếu Công vụ") == ("2", "ALIAS")
    # Multiple business codes carry the UK label; do not select one by spelling.
    assert mapper.map_value("nationality", "UK") == (None, "UNMAPPED")
    assert mapper.map_value("nationality", "Anh") == (None, "UNMAPPED")
