from __future__ import annotations

import base64
import binascii
import io
import re
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, status
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from app.api.production_extraction_routes import _verify_api_key
from app.schemas.visa_form_reading import (
    InternalVisaFormResponse,
    VisaFormCompactPage,
    VisaFormExtractionResponse,
    VisaFormFieldValue,
)
from app.services.business_catalog import BusinessCatalogMapper
from app.services.exceptions import DocumentValidationError, ProductionExtractionError
from app.services.kie_output import clean_field_value
from app.services.multi_source_aggregation import normalize_visa_form_field

router = APIRouter(prefix="/visa-form-extractions", tags=["visa-form-extraction"])

_ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_LEADING_COLON_RE = re.compile(r"^[\s:;.,\-–—|/\\]+")
_TRAILING_JUNK_RE = re.compile(r"[\s:;.,\-–—|/\\]+$")


def _decode_base64_bytes(raw_b64: str) -> bytes:
    cleaned = raw_b64.strip()
    if cleaned.lower().startswith("data:") and "," in cleaned[:128]:
        cleaned = cleaned.split(",", maxsplit=1)[1].strip()
    cleaned = "".join(cleaned.split())
    if not cleaned:
        raise DocumentValidationError("The provided base64 content is empty.")
    padding = len(cleaned) % 4
    if padding:
        cleaned += "=" * (4 - padding)
    try:
        return base64.b64decode(cleaned, validate=False)
    except (binascii.Error, ValueError) as exc:
        try:
            return base64.urlsafe_b64decode(cleaned)
        except Exception:
            raise DocumentValidationError("Invalid base64 content.") from exc


async def _extract_file_bytes_and_name(
    request: Request, max_bytes: int, max_mb: int
) -> tuple[bytes, str]:
    content_type = (request.headers.get("content-type") or "").lower()

    if "application/json" in content_type:
        try:
            body: Any = await request.json()
        except Exception as exc:
            raise DocumentValidationError("Invalid JSON request body.") from exc

        filename = "visa_form"
        b64_value: str | None = None
        if isinstance(body, str):
            b64_value = body
        elif isinstance(body, dict):
            raw_name = body.get("filename") or body.get("file_name") or body.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                filename = Path(raw_name.strip()).name
            for key in (
                "file_base64",
                "image_base64",
                "base64",
                "pdf_base64",
                "file",
                "data",
                "content",
            ):
                val = body.get(key)
                if isinstance(val, str) and val.strip():
                    b64_value = val
                    break
        if not b64_value:
            raise DocumentValidationError(
                "Missing base64 data (expected 'file_base64', 'image_base64', or 'base64')."
            )
        raw_bytes = _decode_base64_bytes(b64_value)
        if len(raw_bytes) > max_bytes:
            raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
        return raw_bytes, filename

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        try:
            filename = "visa_form"
            raw_name = form.get("filename") or form.get("file_name")
            if isinstance(raw_name, str) and raw_name.strip():
                filename = Path(raw_name.strip()).name

            for key in ("file", "image", "document", "pdf", "upload"):
                item = form.get(key)
                if isinstance(item, UploadFile) or hasattr(item, "file"):
                    upload = item  # type: ignore[assignment]
                    if getattr(upload, "filename", None):
                        filename = Path(upload.filename).name
                    suffix = Path(filename).suffix.lower()
                    if suffix and suffix not in _ALLOWED_EXTENSIONS:
                        raise HTTPException(
                            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            detail="Only PDF and image files (PNG/JPG/WEBP/BMP/TIFF) are supported.",
                        )
                    chunks: list[bytes] = []
                    total = 0
                    while chunk := upload.file.read(1024 * 1024):
                        total += len(chunk)
                        if total > max_bytes:
                            raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
                        chunks.append(chunk)
                    raw_bytes = b"".join(chunks)
                    if not raw_bytes:
                        raise DocumentValidationError("The uploaded file is empty.")
                    return raw_bytes, filename

            for key in ("file_base64", "image_base64", "base64", "pdf_base64", "file", "data"):
                val = form.get(key)
                if isinstance(val, str) and val.strip():
                    raw_bytes = _decode_base64_bytes(val)
                    if len(raw_bytes) > max_bytes:
                        raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
                    return raw_bytes, filename

            raise DocumentValidationError(
                "Provide an image/PDF upload ('file') or base64 string ('file_base64' / 'image_base64')."
            )
        finally:
            await form.close()

    raw_body = await request.body()
    if not raw_body:
        raise DocumentValidationError("Request body is empty.")
    if len(raw_body) > max_bytes:
        raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
    return raw_body, "visa_form"


def _ensure_pdf_bytes(raw_bytes: bytes, settings: Any) -> bytes:
    """Pass PDF bytes through as-is; wrap a single image (PNG/JPG/WEBP/...) into a 1-page PDF."""
    if raw_bytes.startswith(b"%PDF-"):
        return raw_bytes
    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DocumentValidationError("Unsupported or corrupted image/PDF file.") from exc
    try:
        if img.width * img.height > settings.max_render_pixels:
            raise DocumentValidationError("Image exceeds the maximum pixel limit.")
        pdf_buf = io.BytesIO()
        img.save(pdf_buf, format="PDF", resolution=float(getattr(settings, "pdf_dpi", 200)))
        return pdf_buf.getvalue()
    finally:
        img.close()


def _clean_raw_text(field_code: str, raw_text: str) -> str:
    cleaned = " ".join(str(raw_text or "").split()).strip()
    cleaned = _LEADING_COLON_RE.sub("", cleaned)
    if field_code not in {"contact_email", "contact_address"}:
        cleaned = _TRAILING_JUNK_RE.sub("", cleaned)
    return cleaned.strip()


def _resolve_field_value(
    field_code: str,
    raw_text: str,
    mapper: BusinessCatalogMapper,
) -> str | None:
    cleaned_raw = _clean_raw_text(field_code, raw_text)
    if not cleaned_raw:
        return None
    normalized = normalize_visa_form_field(field_code, cleaned_raw, mapper)
    picked = next((v for v in normalized if v is not None and str(v).strip()), None)
    val = str(picked).strip() if picked is not None else cleaned_raw
    return clean_field_value(field_code, val)


def _call_cpu_visa_form_service(
    *,
    raw_bytes: bytes,
    filename: str,
    settings: Any,
    mapper: BusinessCatalogMapper,
) -> VisaFormExtractionResponse:
    ocr_url = (getattr(settings, "production_ocr_service_url", "") or "").rstrip("/")
    if not ocr_url:
        raise ProductionExtractionError("PRODUCTION_OCR_SERVICE_URL is not configured.")
    timeout_s = float(getattr(settings, "production_ocr_service_timeout_seconds", 300))

    started = time.perf_counter()
    pdf_bytes = _ensure_pdf_bytes(raw_bytes, settings)
    pdf_name = (
        filename
        if filename.lower().endswith(".pdf")
        else f"{Path(filename).stem or 'visa_form'}.pdf"
    )

    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(
                f"{ocr_url}/visa-forms",
                files={"file": (pdf_name, pdf_bytes, "application/pdf")},
            )
            if resp.status_code == 429:
                raise ProductionExtractionError("OCR CPU worker is busy; please retry.")
            if resp.status_code >= 400:
                raise ProductionExtractionError(
                    f"CPU visa-form extraction failed ({resp.status_code}): {resp.text[:200]}"
                )
            internal = InternalVisaFormResponse.model_validate(resp.json())
    except httpx.TimeoutException as exc:
        raise ProductionExtractionError("CPU visa-form worker timed out.") from exc
    except httpx.HTTPError as exc:
        raise ProductionExtractionError(f"Cannot reach CPU OCR worker: {exc}") from exc

    compact_pages: list[VisaFormCompactPage] = []
    visa_form_count = 0
    for pg in internal.pages:
        fields_map: dict[str, VisaFormFieldValue] = {}
        missing_fields: list[str] = []
        if pg.is_visa_form and pg.reading is not None:
            visa_form_count += 1
            for fld in pg.reading.fields:
                tok_confs = [float(t.confidence) for t in fld.tokens if t.confidence is not None]
                ocr_conf = round(sum(tok_confs) / len(tok_confs), 4) if tok_confs else 0.0
                det_conf = round(float(fld.detector_confidence), 4)
                value = _resolve_field_value(fld.field_code, fld.raw_text, mapper)
                fields_map[fld.field_code] = VisaFormFieldValue(
                    value=value,
                    raw_text=fld.raw_text,
                    confidence=ocr_conf,
                    detector_confidence=det_conf,
                    bbox=list(fld.bbox),
                )
            missing_fields = list(pg.reading.missing_fields)

        compact_pages.append(
            VisaFormCompactPage(
                page_number=pg.page_number,
                page_type=pg.page_type,
                classification_confidence=pg.classification_confidence,
                rotation_angle=pg.rotation_angle,
                is_visa_form=pg.is_visa_form,
                page_width=pg.page_width,
                page_height=pg.page_height,
                fields=fields_map,
                missing_fields=missing_fields,
            )
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return VisaFormExtractionResponse(
        filename=filename,
        page_count=len(compact_pages),
        visa_form_page_count=visa_form_count,
        elapsed_ms=elapsed_ms,
        pages=compact_pages,
    )


@router.post("", response_model=VisaFormExtractionResponse)
async def extract_visa_form(request: Request) -> VisaFormExtractionResponse | Response:
    if not _verify_api_key(request):
        return Response(status_code=status.HTTP_401_UNAUTHORIZED)

    settings = request.app.state.settings
    service = request.app.state.production_extraction_service
    mapper = getattr(service, "_catalog_mapper", None) or BusinessCatalogMapper()

    try:
        raw_bytes, filename = await _extract_file_bytes_and_name(
            request,
            max_bytes=settings.max_file_size_bytes,
            max_mb=settings.max_file_size_mb,
        )
        return await run_in_threadpool(
            _call_cpu_visa_form_service,
            raw_bytes=raw_bytes,
            filename=filename,
            settings=settings,
            mapper=mapper,
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProductionExtractionError as exc:
        code = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if "worker is busy" in str(exc)
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=code, detail=str(exc)) from exc
