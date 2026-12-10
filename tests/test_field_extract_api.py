from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.production_main import create_production_app
from app.schemas.production_extraction import InternalImageOcrResponse, ProductionReadinessResponse
from app.services.business_catalog import BusinessCatalogMapper


class _FakeHttpResponse:
    def __init__(self, payload: dict):
        self.status_code = 200
        self.is_error = False
        self._payload = payload
        self.text = ""

    def json(self):
        return self._payload


class _FakeOcrClient:
    def __init__(self, raw_text: str, confidence: float = 0.97):
        self.raw_text = raw_text
        self.confidence = confidence

    def post(self, url, files=None):
        assert url.endswith("/image-text")
        return _FakeHttpResponse(
            InternalImageOcrResponse(
                raw_text=self.raw_text,
                confidence=self.confidence,
                token_count=1,
                elapsed_ms=25.0,
            ).model_dump()
        )

    def close(self):
        pass


def _make_client(raw_text: str, api_key: str | None = None) -> TestClient:
    settings = Settings(
        _env_file=None,
        production_extraction_enabled=False,
        production_api_key=api_key,
    )
    app = create_production_app(settings)
    svc = app.state.production_extraction_service
    svc._ready = True
    svc._http_client = _FakeOcrClient(raw_text)
    svc._catalog_mapper = BusinessCatalogMapper.from_path(Path("config/business_catalog.v1.json"))
    svc.readiness = lambda: ProductionReadinessResponse(
        enabled=True, ready=True, loading=False, seal_detection_enabled=False, models=[]
    )
    return TestClient(app)


def test_field_extract_without_field_returns_raw_text():
    client = _make_client("  Hello   World  ")
    b64 = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    res = client.post("/api/v1/ocr/field-extract", json={"image_base64": b64})
    assert res.status_code == 200
    data = res.json()
    assert data["field"] is None
    assert data["raw_text"] == "Hello World"
    assert data["value"] == "Hello World"
    assert data["mapping_status"] == "NOT_APPLICABLE"


def test_field_extract_catalog_mapping_nationality_and_gender():
    b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")

    c1 = _make_client("United States of America")
    r1 = c1.post("/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "nationality"})
    assert r1.status_code == 200
    assert r1.json()["value"] == "USA"
    assert r1.json()["mapping_status"] == "MAPPED"

    c2 = _make_client("Bà")
    r2 = c2.post("/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "applicant.gender"})
    assert r2.status_code == 200
    assert r2.json()["field"] == "gender"
    assert r2.json()["value"] == "F"
    assert r2.json()["mapping_status"] == "MAPPED"


def test_field_extract_preserves_full_mrz_code_and_accepts_issuer_context():
    b64 = base64.b64encode(b"image").decode('ascii')
    for raw, issuer, expected in [('PDVNM', None, '1'), ('PO', 'CHN', '3'), ('PO', 'SGP', '2'), ('P<', None, '3')]:
        response = _make_client(raw).post('/api/v1/ocr/field-extract',
            json={'image_base64': b64, 'field': 'passport_type', 'issuing_country': issuer})
        assert response.status_code == 200
        assert response.json()['value'] == expected
        assert response.json()['raw_text'] == raw
    response = _make_client('PO').post('/api/v1/ocr/field-extract',
        data={'field': 'passport_type', 'issuing_country': 'CHN'}, files={'file': ('crop.png', b'image', 'image/png')})
    assert response.status_code == 200 and response.json()['value'] == '3'
    response = _make_client('PO').post('/api/v1/ocr/field-extract', json={'image_base64': b64, 'field': 'passport_type'})
    assert response.json()['value'] is None
    assert set(response.json()['candidates']) == {'2', '3'}


def test_field_extract_organization_ambiguity_does_not_select_first_code():
    b64 = base64.b64encode(b'image').decode('ascii')
    response = _make_client('Embassy of Korea').post('/api/v1/ocr/field-extract',
        json={'image_base64': b64, 'field': 'sender_organization'})
    assert response.status_code == 200
    assert response.json()['value'] is None
    assert response.json()['mapping_status'] == 'AMBIGUOUS'
    assert set(response.json()['candidates']) == {'ERK', 'DHQ1'}


def test_field_extract_date_passport_and_full_name_normalization():
    b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")

    r_date = _make_client("August 10, 2026").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "entry_date"}
    )
    assert r_date.status_code == 200
    assert r_date.json()["value"] == "10/08/2026"
    assert r_date.json()["mapping_status"] == "NORMALIZED"

    r_pp = _make_client("HA 0000063").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "passport_number"}
    )
    assert r_pp.status_code == 200
    assert r_pp.json()["value"] == "HA0000063"
    assert r_pp.json()["mapping_status"] == "NORMALIZED"

    r_name = _make_client("Ciara Sarah Richards,").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "full_name"}
    )
    assert r_name.status_code == 200
    assert r_name.json()["value"] == "CIARA SARAH RICHARDS"
    assert r_name.json()["mapping_status"] == "NORMALIZED"

    # passport_no alias preserves caller field name and normalizes passport number
    r_ppno = _make_client(": X00104975").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "passport_no"}
    )
    assert r_ppno.status_code == 200
    assert r_ppno.json()["field"] == "passport_no"
    assert r_ppno.json()["value"] == "X00104975"
    assert r_ppno.json()["mapping_status"] == "NORMALIZED"

    # CTC stuttered date year & fuzzy number_of_entries (1/2)
    r_stutter_date = _make_client("10/08/20028").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "exit_date"}
    )
    assert r_stutter_date.status_code == 200
    assert r_stutter_date.json()["value"] == "10/08/2028"
    assert r_stutter_date.json()["mapping_status"] == "NORMALIZED"

    r_entries = _make_client("Mulultiplee").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "number_of_entries"}
    )
    assert r_entries.status_code == 200
    assert r_entries.json()["value"] == "2"
    assert r_entries.json()["mapping_status"] == "MAPPED"


def test_field_extract_enforces_api_key():
    client = _make_client("NG4", api_key="secret123")
    b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    assert client.post("/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "visa_type"}).status_code == 401
    ok = client.post(
        "/api/v1/ocr/field-extract",
        json={"image_base64": b64, "field": "visa_type"},
        headers={"X-API-Key": "secret123"},
    )
    assert ok.status_code == 200
    assert ok.json()["value"] == "NG4"
    assert ok.json()["mapping_status"] == "MAPPED"


def test_field_extract_broad_date_formats_and_ocr_stutters():
    b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    cases = [
        ("Từ ngày: 10/08/2026", "entry_date", "10/08/2026"),
        ("DOB 21.08.1988", "date_of_birth", "21/08/1988"),
        ("2026-08-10", "entry_date", "10/08/2026"),
        ("20026-08-10", "entry_date", "10/08/2026"),
        ("10 08 2026", "entry_date", "10/08/2026"),
        ("1O/08/2026", "entry_date", "10/08/2026"),
        ("l0/08/2026", "entry_date", "10/08/2026"),
        ("100/08/2026", "entry_date", "10/08/2026"),
        ("10/008/2026", "entry_date", "10/08/2026"),
        ("10/08/20028", "exit_date", "10/08/2028"),
        ("08/25/2027", "exit_date", "25/08/2027"),
        ("10082026", "entry_date", "10/08/2026"),
        ("20260810", "entry_date", "10/08/2026"),
        ("10/08/26", "entry_date", "10/08/2026"),
        ("21/08/88", "date_of_birth", "21/08/1988"),
        ("11 MAR / MARS 2029", "passport_expiration", "11/03/2029"),
        ("21 AUG/AOÛT 1988", "date_of_birth", "21/08/1988"),
        ("16 FEB/FÉV 2028", "passport_expiration", "16/02/2028"),
        ("1er mai 2026", "entry_date", "01/05/2026"),
        ("Augusst 10, 20026", "entry_date", "10/08/2026"),
        ("Septtember 3, 2026", "entry_date", "03/09/2026"),
        ("Hà Nội, ngày 3 tháang 12 năam 20026", "issue_date", "03/12/2026"),
    ]
    for raw, fld, expected in cases:
        res = _make_client(raw).post(
            "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": fld}
        )
        assert res.status_code == 200, f"failed HTTP for {raw!r}"
        body = res.json()
        assert body["value"] == expected, f"raw={raw!r} fld={fld}: got {body}"
        assert body["mapping_status"] == "NORMALIZED"

    # Invalid calendar date must not normalize
    bad = _make_client("32/13/2026").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "entry_date"}
    )
    assert bad.status_code == 200
    assert bad.json()["mapping_status"] == "UNMAPPED"


def test_field_extract_strong_catalog_and_identity_normalization():
    b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    catalog_cases = [
        ("Số lần nhập cảnh: Mulultiplee", "number_of_entries", "2"),
        ("Nhiiều lần", "number_of_entries", "2"),
        ("Single-entry visa", "number_of_entries", "1"),
        ("F / NỮ", "gender", "F"),
        ("M / NAM", "gender", "M"),
        ("Femaale", "gender", "F"),
        ("Hộ chiếu công vụ", "passport_type", "2"),
        ("Diplomatikk passport", "passport_type", "1"),
        ("P<", "passport_type", "3"),
        ("Thị thực NG 4", "visa_type", "NG4"),
        ("Visa NG-2", "visa_type", "NG2"),
        ("Quốc tịch: Nhâật Bản", "nationality", "JPN"),
        ("JAPAN / NHẬT BẢN", "nationality", "JPN"),
        ("Viêệt Nam", "nationality", "VNM"),
        ("United Statess", "nationality", "USA"),
    ]
    for raw, fld, expected in catalog_cases:
        res = _make_client(raw).post(
            "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": fld}
        )
        assert res.status_code == 200
        body = res.json()
        assert body["field"] == fld
        assert body["value"] == expected, f"raw={raw!r} fld={fld}: got {body}"
        assert body["mapping_status"] == "MAPPED"

    # Identity with label prefix
    r_pp = _make_client("Passport No.: X00104975").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "passport_no"}
    )
    assert r_pp.json()["field"] == "passport_no"
    assert r_pp.json()["value"] == "X00104975"

    r_nm = _make_client("1. Full name: CIARA SARAH RICHARDS 3").post(
        "/api/v1/ocr/field-extract", json={"image_base64": b64, "field": "full_name"}
    )
    assert r_nm.json()["value"] == "CIARA SARAH RICHARDS"
