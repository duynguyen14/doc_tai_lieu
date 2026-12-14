from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from app.schemas.production_extraction import (
    InternalImageOcrResponse,
    ProductionOcrResponse,
    ProductionPageClassificationResponse,
    ProductionReadinessResponse,
)
from app.schemas.visa_form_reading import InternalVisaFormResponse
from app.services.exceptions import DocumentValidationError, ProductionExtractionError
from app.services.production_ocr import ProductionOcrService

router = APIRouter(prefix="/internal/v1/ocr", tags=["production-ocr-internal"])


def _service(request: Request) -> ProductionOcrService:
    return request.app.state.production_ocr_service


@router.get("/readiness", response_model=ProductionReadinessResponse)
def production_ocr_readiness(request: Request) -> ProductionReadinessResponse:
    return _service(request).readiness()


@router.post("/page-classifications", response_model=ProductionPageClassificationResponse)
def preview_page_classifications(
    request: Request,
    file: Annotated[UploadFile, File(description="Scanned PDF document")],
) -> ProductionPageClassificationResponse:
    service = _service(request)
    readiness = service.readiness()
    if not readiness.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production OCR service is disabled by configuration.",
        )
    if not readiness.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=readiness.error or "Production OCR models are not ready.",
        )

    settings = request.app.state.settings
    filename = Path(file.filename or "document.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with tempfile.TemporaryDirectory(prefix="classification-preview-upload-") as temp_dir:
            pdf_path = Path(temp_dir) / "input.pdf"
            with pdf_path.open("wb") as output:
                while chunk := file.file.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_file_size_bytes:
                        raise DocumentValidationError(
                            f"File exceeds the {settings.max_file_size_mb} MB limit."
                        )
                    digest.update(chunk)
                    output.write(chunk)
            if total_bytes == 0:
                raise DocumentValidationError("The uploaded file is empty.")
            with pdf_path.open("rb") as source:
                if source.read(5) != b"%PDF-":
                    raise DocumentValidationError(
                        "The uploaded file does not have a PDF signature."
                    )
            return service.preview_page_classifications(
                pdf_path=pdf_path,
                filename=filename,
                sha256=digest.hexdigest(),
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
    finally:
        file.file.close()


@router.post("/reconstruct", response_model=ProductionOcrResponse)
def reconstruct_document_text(
    request: Request,
    file: Annotated[UploadFile, File(description="Scanned PDF document")],
    include_kie_inputs: bool = False,
) -> ProductionOcrResponse:
    service = _service(request)
    readiness = service.readiness()
    if not readiness.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production OCR service is disabled by configuration.",
        )
    if not readiness.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=readiness.error or "Production OCR models are not ready.",
        )

    settings = request.app.state.settings
    filename = Path(file.filename or "document.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with tempfile.TemporaryDirectory(prefix="production-ocr-upload-") as temp_dir:
            pdf_path = Path(temp_dir) / "input.pdf"
            with pdf_path.open("wb") as output:
                while chunk := file.file.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_file_size_bytes:
                        raise DocumentValidationError(
                            f"File exceeds the {settings.max_file_size_mb} MB limit."
                        )
                    digest.update(chunk)
                    output.write(chunk)
            if total_bytes == 0:
                raise DocumentValidationError("The uploaded file is empty.")
            with pdf_path.open("rb") as source:
                if source.read(5) != b"%PDF-":
                    raise DocumentValidationError(
                        "The uploaded file does not have a PDF signature."
                    )
            return service.reconstruct(
                pdf_path=pdf_path,
                filename=filename,
                sha256=digest.hexdigest(),
                **({"include_kie_inputs": True} if include_kie_inputs else {}),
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
    finally:
        file.file.close()


@router.post("/image-text", response_model=InternalImageOcrResponse)
def ocr_single_image_text(
    request: Request,
    file: Annotated[UploadFile, File(description="Cropped or full image (PNG/JPG/WEBP)")],
) -> InternalImageOcrResponse:
    service = _service(request)
    readiness = service.readiness()
    if not readiness.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production OCR service is disabled by configuration.",
        )
    if not readiness.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=readiness.error or "Production OCR models are not ready.",
        )
    settings = request.app.state.settings
    try:
        raw_bytes = file.file.read(settings.max_file_size_bytes + 1)
        if not raw_bytes:
            raise DocumentValidationError("The uploaded image is empty.")
        if len(raw_bytes) > settings.max_file_size_bytes:
            raise DocumentValidationError(
                f"File exceeds the {settings.max_file_size_mb} MB limit."
            )
        return service.ocr_image_bytes(raw_bytes)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProductionExtractionError as exc:
        code = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if "worker is busy" in str(exc)
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    finally:
        file.file.close()


@router.post("/visa-forms", response_model=InternalVisaFormResponse)
def extract_visa_forms_internal(
    request: Request,
    file: Annotated[UploadFile, File(description="Scanned PDF document")],
) -> InternalVisaFormResponse:
    service = _service(request)
    readiness = service.readiness()
    if not readiness.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production OCR service is disabled by configuration.",
        )
    if not readiness.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=readiness.error or "Production OCR models are not ready.",
        )
    settings = request.app.state.settings
    filename = Path(file.filename or "document.pdf").name
    total_bytes = 0
    try:
        with tempfile.TemporaryDirectory(prefix="visa-form-internal-upload-") as temp_dir:
            pdf_path = Path(temp_dir) / "input.pdf"
            with pdf_path.open("wb") as output:
                while chunk := file.file.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_file_size_bytes:
                        raise DocumentValidationError(
                            f"File exceeds the {settings.max_file_size_mb} MB limit."
                        )
                    output.write(chunk)
            if total_bytes == 0:
                raise DocumentValidationError("The uploaded file is empty.")
            with pdf_path.open("rb") as source:
                if source.read(5) != b"%PDF-":
                    raise DocumentValidationError(
                        "The uploaded file does not have a PDF signature."
                    )
            return service.extract_visa_forms(pdf_path=pdf_path, filename=filename)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProductionExtractionError as exc:
        code = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if "worker is busy" in str(exc)
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    finally:
        file.file.close()
