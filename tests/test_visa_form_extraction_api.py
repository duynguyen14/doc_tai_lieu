from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.production_main import create_production_app


def _sample_png_bytes(width: int = 320, height: int = 440) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


def _make_fake_client(is_visa_form: bool, page_type: str = "VISA_APPLICATION_FORM", rotation: int = 0):
    class _FakeHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url: str, files: dict | None = None):
            assert url.endswith("/visa-forms")
            assert files is not None
            reading = None
            if is_visa_form:
                reading = {
                    "page_number": 1,
                    "page_width": 440 if rotation in (90, 270) else 320,
                    "page_height": 320 if rotation in (90, 270) else 440,
                    "fields": [
                        {
                            "field_code": "full_name",
                            "bbox": [10, 20, 200, 50],
                            "crop_bbox": [2, 12, 208, 58],
                            "detector_confidence": 0.96123,
                            "raw_text": ": NGUYEN VAN A,",
                            "tokens": [
                                {"text": "NGUYEN", "confidence": 0.95, "bbox": [10, 20, 80, 50]},
                                {"text": "VAN", "confidence": 0.91, "bbox": [85, 20, 140, 50]},
                                {"text": "A,", "confidence": 0.90, "bbox": [145, 20, 190, 50]},
                            ],
                        },
                        {
                            "field_code": "passport_number",
                            "bbox": [10, 80, 180, 110],
                            "crop_bbox": [2, 72, 188, 118],
                            "detector_confidence": 0.942,
                            "raw_text": ": AA1138080",
                            "tokens": [
                                {"text": "AA1138080", "confidence": 0.93, "bbox": [10, 80, 180, 110]}
                            ],
                        },
                    ],
                    "missing_fields": ["contact_email"],
                    "warnings": [],
                }
            return _FakeResponse(
                200,
                {
                    "filename": "form.pdf",
                    "page_count": 1,
                    "visa_form_page_count": 1 if is_visa_form else 0,
                    "elapsed_ms": 150.0,
                    "pages": [
                        {
                            "page_number": 1,
                            "page_type": page_type,
                            "classification_confidence": 0.985,
                            "rotation_angle": rotation,
                            "is_visa_form": is_visa_form,
                            "page_width": 440 if rotation in (90, 270) else 320,
                            "page_height": 320 if rotation in (90, 270) else 440,
                            "reading": reading,
                        }
                    ],
                },
            )

    return _FakeHttpxClient


def test_cpu_visa_form_extraction_api(monkeypatch):
    import app.api.visa_form_extraction_routes as mod

    settings = Settings(
        production_extraction_enabled=False,
        production_api_key="test-secret-key",
        production_ocr_service_url="http://127.0.0.1:18001/internal/v1/ocr",
    )
    app = create_production_app(settings)
    client = TestClient(app)
    png_bytes = _sample_png_bytes(320, 440)

    # 1. Missing API key -> 401
    r_unauth = client.post(
        "/api/v1/visa-form-extractions",
        files={"file": ("form.png", png_bytes, "image/png")},
    )
    assert r_unauth.status_code == 401

    # 2. Valid rotated VISA_APPLICATION_FORM -> compact Type A output
    monkeypatch.setattr(mod.httpx, "Client", _make_fake_client(True, "VISA_APPLICATION_FORM", 270))
    r_ok = client.post(
        "/api/v1/visa-form-extractions",
        headers={"X-API-Key": "test-secret-key"},
        files={"file": ("form.png", png_bytes, "image/png")},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["page_count"] == 1
    assert data["visa_form_page_count"] == 1
    pg = data["pages"][0]
    assert pg["is_visa_form"] is True
    assert pg["page_type"] == "VISA_APPLICATION_FORM"
    assert pg["rotation_angle"] == 270
    assert pg["fields"]["full_name"]["value"] == "NGUYEN VAN A"
    assert pg["fields"]["passport_number"]["value"] == "AA1138080"
    assert pg["missing_fields"] == ["contact_email"]

    # 3. Non-visa-form (HO_CHIEU) via JSON base64 -> skipped cleanly
    monkeypatch.setattr(mod.httpx, "Client", _make_fake_client(False, "PASSPORT_FRONT", 0))
    r_skip = client.post(
        "/api/v1/visa-form-extractions",
        headers={"X-API-Key": "test-secret-key"},
        json={"filename": "pp.png", "file_base64": base64.b64encode(png_bytes).decode("ascii")},
    )
    assert r_skip.status_code == 200
    d2 = r_skip.json()
    assert d2["visa_form_page_count"] == 0
    assert d2["pages"][0]["is_visa_form"] is False
    assert d2["pages"][0]["page_type"] == "PASSPORT_FRONT"
    assert d2["pages"][0]["fields"] == {}
