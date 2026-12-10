from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from starlette.datastructures import UploadFile
from starlette.concurrency import run_in_threadpool

from app.schemas.production_extraction import (
    DocumentPageClassificationSummary,
    FieldExtractResponse,
    GroundedBusinessOutput,
    MultiValueBusinessApplicant,
    MultiValueBusinessNote,
    MultiValueBusinessOutput,
    ProductionExtractionResponse,
    ScoredBusinessOutput,
)
from app.services.exceptions import DocumentValidationError, ProductionExtractionError
from app.services.production_extraction import ProductionExtractionService

router = APIRouter(prefix="/document-extractions", tags=["production-extraction"])


def _service(request: Request) -> ProductionExtractionService:
    return request.app.state.production_extraction_service


def _verify_api_key(request: Request) -> bool:
    settings = request.app.state.settings
    expected_key = (getattr(settings, "production_api_key", None) or "").strip()
    if not expected_key:
        return True

    configured_header = (
        getattr(settings, "production_api_key_header", None) or "X-API-Key"
    ).strip()
    candidate_headers = [
        configured_header,
        "X-API-Key",
        "X-Request-Key",
        "api-key",
        "key",
        "Authorization",
    ]
    for header_name in candidate_headers:
        raw_val = request.headers.get(header_name)
        if not raw_val:
            continue
        token = raw_val.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if hmac.compare_digest(token, expected_key):
            return True
    return False


def _decode_base64_pdf(raw_b64: str) -> bytes:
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
            raise DocumentValidationError("Invalid base64-encoded PDF content.") from exc


async def _extract_pdf_bytes_and_filename(
    request: Request, max_bytes: int, max_mb: int
) -> tuple[bytes, str]:
    content_type = (request.headers.get("content-type") or "").lower()

    if "application/json" in content_type:
        try:
            body: Any = await request.json()
        except Exception as exc:
            raise DocumentValidationError("Invalid JSON request body.") from exc

        filename = "document.pdf"
        b64_value: str | None = None
        if isinstance(body, str):
            b64_value = body
        elif isinstance(body, dict):
            raw_name = body.get("filename") or body.get("file_name") or body.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                filename = Path(raw_name.strip()).name
                if not filename.lower().endswith(".pdf"):
                    filename = f"{filename}.pdf"
            for key in ("file_base64", "base64", "pdf_base64", "file", "data", "content"):
                val = body.get(key)
                if isinstance(val, str) and val.strip():
                    b64_value = val
                    break
        if not b64_value:
            raise DocumentValidationError(
                "Missing PDF base64 data (expected 'file_base64' or 'base64' field)."
            )
        pdf_bytes = _decode_base64_pdf(b64_value)
        if len(pdf_bytes) > max_bytes:
            raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
        return pdf_bytes, filename

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        try:
            filename = "document.pdf"
            raw_name = form.get("filename") or form.get("file_name")
            if isinstance(raw_name, str) and raw_name.strip():
                filename = Path(raw_name.strip()).name

            # 1. Check uploaded file field
            for key in ("file", "document", "pdf"):
                item = form.get(key)
                if isinstance(item, UploadFile) or hasattr(item, "file"):
                    upload = item  # type: ignore[assignment]
                    if getattr(upload, "filename", None):
                        filename = Path(upload.filename).name
                    if Path(filename).suffix.lower() != ".pdf":
                        raise HTTPException(
                            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            detail="Only PDF files are supported.",
                        )
                    chunks: list[bytes] = []
                    total = 0
                    while chunk := upload.file.read(1024 * 1024):
                        total += len(chunk)
                        if total > max_bytes:
                            raise DocumentValidationError(
                                f"File exceeds the {max_mb} MB limit."
                            )
                        chunks.append(chunk)
                    raw_bytes = b"".join(chunks)
                    if not raw_bytes:
                        raise DocumentValidationError("The uploaded file is empty.")
                    if not raw_bytes.startswith(b"%PDF-"):
                        try:
                            raw_bytes = _decode_base64_pdf(
                                raw_bytes.decode("utf-8", errors="ignore")
                            )
                        except Exception:
                            pass
                    return raw_bytes, filename

            # 2. Check base64 string inside form fields
            for key in ("file_base64", "base64", "pdf_base64", "file", "data"):
                val = form.get(key)
                if isinstance(val, str) and val.strip():
                    if not filename.lower().endswith(".pdf"):
                        filename = f"{filename}.pdf"
                    pdf_bytes = _decode_base64_pdf(val)
                    if len(pdf_bytes) > max_bytes:
                        raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
                    return pdf_bytes, filename

            raise DocumentValidationError(
                "Provide either a PDF file upload ('file') or base64 string "
                "('file_base64' / 'base64')."
            )
        finally:
            await form.close()

    # Fallback: raw body as base64 or PDF bytes
    raw_body = await request.body()
    if not raw_body:
        raise DocumentValidationError("Request body is empty.")
    if raw_body.startswith(b"%PDF-"):
        if len(raw_body) > max_bytes:
            raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
        return raw_body, "document.pdf"
    pdf_bytes = _decode_base64_pdf(raw_body.decode("utf-8", errors="ignore"))
    if len(pdf_bytes) > max_bytes:
        raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
    return pdf_bytes, "document.pdf"


async def _run_extraction_pipeline(request: Request) -> ProductionExtractionResponse:
    service = _service(request)
    readiness = await run_in_threadpool(service.readiness)
    if not readiness.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production extraction is disabled by configuration.",
        )
    if not readiness.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=readiness.error or "Production models are not ready.",
        )

    settings = request.app.state.settings
    try:
        pdf_bytes, filename = await _extract_pdf_bytes_and_filename(
            request,
            max_bytes=settings.max_file_size_bytes,
            max_mb=settings.max_file_size_mb,
        )
        if not pdf_bytes:
            raise DocumentValidationError("The uploaded file is empty.")
        if not pdf_bytes.startswith(b"%PDF-"):
            raise DocumentValidationError(
                "The uploaded file does not have a PDF signature."
            )
        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        with tempfile.TemporaryDirectory(prefix="production-upload-") as temp_dir:
            pdf_path = Path(temp_dir) / "input.pdf"
            pdf_path.write_bytes(pdf_bytes)
            return await run_in_threadpool(
                service.extract,
                pdf_path=pdf_path,
                filename=filename,
                sha256=sha256,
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


_DEFAULT_PAGE_TYPE_MAPPING: dict[str, str] = {
    "DIPLOMATIC_NOTE": "DIPLOMATIC_NOTE",
    "VISA_APPLICATION_FORM": "VISA_APPLICATION_FORM",
    "PASSPORT_FRONT": "PASSPORT_FRONT",
    "VISA_REQUEST_OFFICIAL_LETTER": "OTHER",
    "OTHER": "OTHER",
}
_PAGE_TYPE_MAP_CACHE: dict[str, tuple[float, str, dict[str, str]]] = {}


def _load_page_type_mapping(mapping_path: Path | None) -> tuple[str, dict[str, str]]:
    """Load public page_type mapping from JSON with mtime-based hot reload."""
    if mapping_path is None or not mapping_path.is_file():
        return "OTHER", _DEFAULT_PAGE_TYPE_MAPPING
    key = str(mapping_path.resolve())
    try:
        mtime = mapping_path.stat().st_mtime
    except OSError:
        return "OTHER", _DEFAULT_PAGE_TYPE_MAPPING
    cached = _PAGE_TYPE_MAP_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2]
    try:
        raw = json.loads(mapping_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("mapping"), dict):
            default_label = str(raw.get("default") or "OTHER").strip() or "OTHER"
            mapping = {
                str(k).strip(): str(v).strip()
                for k, v in raw["mapping"].items()
                if str(k).strip() and str(v).strip()
            }
        elif isinstance(raw, dict):
            default_label = str(raw.get("default") or "OTHER").strip() or "OTHER"
            mapping = {
                str(k).strip(): str(v).strip()
                for k, v in raw.items()
                if str(k).strip() and str(k).strip() != "default" and str(v).strip()
            }
        else:
            return "OTHER", _DEFAULT_PAGE_TYPE_MAPPING
    except Exception:
        return "OTHER", _DEFAULT_PAGE_TYPE_MAPPING
    _PAGE_TYPE_MAP_CACHE[key] = (mtime, default_label, mapping)
    return default_label, mapping


def _page_summaries(
    result: ProductionExtractionResponse,
    settings: Any = None,
) -> list[DocumentPageClassificationSummary]:
    from app.services.kie_output import is_usable_passport_mrz
    from app.services.multi_source_aggregation import _passport_key

    mapping_path: Path | None = None
    if settings is not None:
        raw_path = getattr(settings, "production_page_type_mapping_path", None)
        if raw_path is not None:
            resolver = getattr(settings, "resolve_optional_project_path", None)
            mapping_path = resolver(raw_path) if callable(resolver) else Path(raw_path)
    default_label, mapping = _load_page_type_mapping(mapping_path)

    passport_no_by_page: dict[int, str] = {}
    for vf_page in getattr(result, "visa_form_results", None) or []:
        for fld in vf_page.fields or []:
            if fld.field_code == "passport_number":
                pp = _passport_key(fld.raw_text)
                if len(pp) >= 5:
                    passport_no_by_page[vf_page.page_number] = pp
                    break
    for mrz in getattr(result, "passport_results", None) or []:
        if not is_usable_passport_mrz(mrz):
            continue
        doc_no = _passport_key((mrz.fields or {}).get("document_number"))
        if len(doc_no) >= 5:
            passport_no_by_page[mrz.page_number] = doc_no

    return [
        DocumentPageClassificationSummary(
            page_number=p.page_number,
            page_type=mapping.get(p.page_type, default_label),
            classification_confidence=p.classification_confidence,
            used_for_extraction=p.used_for_extraction,
            passport_no=passport_no_by_page.get(p.page_number),
        )
        for p in (result.pages or [])
    ]


@router.post("", response_model=ScoredBusinessOutput)
async def create_document_extraction(
    request: Request,
) -> ScoredBusinessOutput | Response:
    if not _verify_api_key(request):
        return Response(status_code=status.HTTP_401_UNAUTHORIZED)
    result = await _run_extraction_pipeline(request)
    pages = _page_summaries(result, request.app.state.settings)
    from app.services.scored_output import scored_output
    if result.multi_source_output is None:
        output = MultiValueBusinessOutput(
            note=MultiValueBusinessNote(
                note_number=[result.extraction.note.note_number],
                sender_organization=[result.extraction.note.sender_organization],
                request_type_code=[result.extraction.note.request_type_code],
            ),
            applicants=[
                MultiValueBusinessApplicant(
                    **{
                        field: [getattr(item, field, None)]
                        for field in MultiValueBusinessApplicant.model_fields
                    }
                )
                for item in result.extraction.applicants
            ],
            pages=pages,
        )
    else:
        output = result.multi_source_output.model_copy(update={"pages": pages})
    return scored_output(output, result.grounded_output)


@router.post("/grounded", response_model=GroundedBusinessOutput)
async def create_document_extraction_grounded(
    request: Request,
) -> GroundedBusinessOutput | Response:
    if not _verify_api_key(request):
        return Response(status_code=status.HTTP_401_UNAUTHORIZED)
    result = await _run_extraction_pipeline(request)
    pages = _page_summaries(result, request.app.state.settings)
    if result.grounded_output is not None:
        return result.grounded_output.model_copy(update={"pages": pages})
    from app.services.kie_output import grounded_from_multi_value

    base = result.multi_source_output or MultiValueBusinessOutput(
        note=MultiValueBusinessNote(), applicants=[]
    )
    grounded = grounded_from_multi_value(
        base, engine=result.engine, fallback_used=False, warnings=result.warnings
    )
    return grounded.model_copy(update={"pages": pages})


@router.post("/debug", response_model=ProductionExtractionResponse)
async def create_document_extraction_debug(
    request: Request,
) -> ProductionExtractionResponse | Response:
    if not _verify_api_key(request):
        return Response(status_code=status.HTTP_401_UNAUTHORIZED)
    return await _run_extraction_pipeline(request)


ocr_router = APIRouter(prefix="/ocr", tags=["field-ocr"])


async def _extract_image_bytes_and_field(
    request: Request, max_bytes: int, max_mb: int
) -> tuple[bytes, str | None, dict[str, str]]:
    def context(values):
        return {key: str(values[key]).strip() for key in ('issuing_country', 'issue_date')
                if values.get(key) is not None and str(values[key]).strip()}
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        try:
            body: Any = await request.json()
        except Exception as exc:
            raise DocumentValidationError("Invalid JSON request body.") from exc
        if not isinstance(body, dict):
            raise DocumentValidationError("JSON body must be an object.")
        raw_b64 = (
            body.get("image_base64")
            or body.get("file_base64")
            or body.get("base64")
            or body.get("file")
            or body.get("data")
        )
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise DocumentValidationError(
                "Missing base64 image field ('image_base64', 'file_base64', or 'base64')."
            )
        img_bytes = _decode_base64_pdf(raw_b64)
        if len(img_bytes) > max_bytes:
            raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
        field_val = body.get("field")
        field_str = str(field_val).strip() if field_val is not None and str(field_val).strip() else None
        return img_bytes, field_str, context(body)

    if "multipart/form-data" in content_type:
        form = await request.form()
        try:
            field_val = form.get("field")
            field_str = str(field_val).strip() if field_val is not None and str(field_val).strip() else None
            for key in ("file", "image", "upload"):
                item = form.get(key)
                if isinstance(item, UploadFile):
                    img_bytes = await item.read()
                    if len(img_bytes) > max_bytes:
                        raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
                    return img_bytes, field_str, context(form)
            for key in ("image_base64", "file_base64", "base64"):
                val = form.get(key)
                if isinstance(val, str) and val.strip():
                    img_bytes = _decode_base64_pdf(val)
                    if len(img_bytes) > max_bytes:
                        raise DocumentValidationError(f"File exceeds the {max_mb} MB limit.")
                    return img_bytes, field_str, context(form)
            raise DocumentValidationError("Multipart form must include an image 'file' or 'image_base64'.")
        finally:
            await form.close()

    raise DocumentValidationError("Content-Type must be application/json or multipart/form-data.")


@ocr_router.post("/field-extract", response_model=FieldExtractResponse)
async def extract_single_field_ocr(
    request: Request,
) -> FieldExtractResponse | Response:
    if not _verify_api_key(request):
        return Response(status_code=status.HTTP_401_UNAUTHORIZED)
    service = _service(request)
    readiness = await run_in_threadpool(service.readiness)
    if not readiness.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production extraction is disabled by configuration.",
        )
    if not readiness.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=readiness.error or "Production models are not ready.",
        )
    settings = request.app.state.settings
    try:
        img_bytes, field_name, mapping_context = await _extract_image_bytes_and_field(
            request,
            max_bytes=settings.max_file_size_bytes,
            max_mb=settings.max_file_size_mb,
        )
        if not img_bytes:
            raise DocumentValidationError("The uploaded image is empty.")
        return await run_in_threadpool(
            service.extract_field_from_image,
            image_bytes=img_bytes,
            field=field_name,
            **mapping_context,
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


