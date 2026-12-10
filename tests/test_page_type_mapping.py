from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from app.api.production_extraction_routes import _page_summaries
from app.core.config import Settings


def _fake_result(types: list[str]):
    return SimpleNamespace(
        pages=[
            SimpleNamespace(
                page_number=i + 1,
                page_type=t,
                classification_confidence=0.95,
                used_for_extraction=True,
            )
            for i, t in enumerate(types)
        ]
    )


def test_default_page_type_mapping_file():
    settings = Settings(_env_file=None)
    res = _fake_result(
        [
            "DIPLOMATIC_NOTE",
            "VISA_APPLICATION_FORM",
            "PASSPORT_FRONT",
            "VISA_REQUEST_OFFICIAL_LETTER",
            "SOME_UNKNOWN_CLASS",
        ]
    )
    pages = _page_summaries(res, settings)
    assert [p.page_type for p in pages] == [
        "DIPLOMATIC_NOTE",
        "VISA_APPLICATION_FORM",
        "HO_CHIEU",
        "KHAC",
        "KHAC",
    ]


def test_custom_json_mapping_and_hot_reload(tmp_path: Path):
    cfg_file = tmp_path / "custom_map.json"
    cfg_file.write_text(
        json.dumps(
            {
                "default": "KHAC",
                "mapping": {
                    "DIPLOMATIC_NOTE": "CONG_HAM",
                    "PASSPORT_FRONT": "HO_CHIEU",
                },
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, production_page_type_mapping_path=cfg_file)
    res = _fake_result(["DIPLOMATIC_NOTE", "PASSPORT_FRONT", "VISA_REQUEST_OFFICIAL_LETTER"])
    assert [p.page_type for p in _page_summaries(res, settings)] == ["CONG_HAM", "HO_CHIEU", "KHAC"]

    # Edit file and bump mtime -> hot reload without restart
    cfg_file.write_text(
        json.dumps(
            {
                "default": "OTHER",
                "mapping": {
                    "DIPLOMATIC_NOTE": "NOTE_V2",
                    "PASSPORT_FRONT": "PP_V2",
                    "VISA_REQUEST_OFFICIAL_LETTER": "CONG_VAN",
                },
            }
        ),
        encoding="utf-8",
    )
    st = cfg_file.stat()
    os.utime(cfg_file, (st.st_atime + 2.0, st.st_mtime + 2.0))
    assert [p.page_type for p in _page_summaries(res, settings)] == ["NOTE_V2", "PP_V2", "CONG_VAN"]


def test_page_summaries_include_passport_no_for_visa_form_and_passport():
    from app.schemas.production_extraction import PassportMrzPageResult
    from app.schemas.visa_form_reading import VisaFormFieldReading, VisaFormPageReading

    settings = Settings(_env_file=None)
    res = _fake_result(["DIPLOMATIC_NOTE", "VISA_APPLICATION_FORM", "PASSPORT_FRONT", "OTHER"])
    res.visa_form_results = [
        VisaFormPageReading(
            page_number=2,
            page_width=1654,
            page_height=2339,
            fields=[
                VisaFormFieldReading(
                    field_code="passport_number",
                    bbox=[100, 100, 300, 150],
                    crop_bbox=[92, 92, 308, 158],
                    detector_confidence=0.95,
                    raw_text=": X00104975",
                )
            ],
        )
    ]
    res.passport_results = [
        PassportMrzPageResult(
            page_number=3,
            found=True,
            checksum_pass=True,
            fields={"document_number": "X00104975"},
            mrz_bbox=[50, 900, 1500, 1100],
            page_width=1654,
            page_height=2339,
        )
    ]
    pages = _page_summaries(res, settings)
    assert [(p.page_number, p.page_type, p.passport_no) for p in pages] == [
        (1, "DIPLOMATIC_NOTE", None),
        (2, "VISA_APPLICATION_FORM", "X00104975"),
        (3, "HO_CHIEU", "X00104975"),
        (4, "KHAC", None),
    ]

