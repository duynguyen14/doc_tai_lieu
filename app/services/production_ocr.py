from __future__ import annotations

import base64
import hashlib
import logging
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from app.core.config import DevicePreference, Settings
from app.domain.types import RenderedPage
from app.schemas.production_extraction import (
    KieOcrPage,
    KieOcrToken,
    PassportMrzBatchRequest,
    PassportMrzBatchResponse,
    PassportMrzPageInput,
    PassportMrzPageResult,
    PassportMrzReadinessResponse,
    ProductionModelStatus,
    ProductionOcrResponse,
    ProductionOcrTiming,
    ProductionPageClassificationPreview,
    ProductionPageClassificationResponse,
    ProductionPageClassificationTiming,
    ProductionPageClassScore,
    ProductionPageResult,
    ProductionReadinessResponse,
)
from app.services.exceptions import ProductionExtractionError
from app.services.pdf_renderer import PdfRenderer
from app.services.text_reconstruction import (
    PageReconstructionInput,
    ReconstructionToken,
    reconstruct_case,
)

LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from PIL import Image

    from app.models.ocr_preprocessing import ContentDetection
    from app.models.onnx_page_classifier import OnnxPageClassifier
    from app.models.paddle_ocr_engine import OcrTokenPrediction, PaddleOcrEngine
    from app.models.paddle_orientation import PaddleOrientationClassifier


@dataclass
class _PreparedPage:
    page_number: int
    image: Image.Image
    image_bytes: bytes | None
    width: int
    height: int
    rotation_angle: int
    orientation_confidence: float
    content_detection: ContentDetection | None = None
    original_width: int = 0
    original_height: int = 0

    def close(self) -> None:
        self.image.close()


@dataclass
class _OcrPage:
    prepared: _PreparedPage
    page_type: str
    tokens: list[OcrTokenPrediction]


class ProductionOcrService:
    """Private single-flight PDF -> reconstructed text service.

    This process owns ONNX classification and Paddle orientation/OCR only. It
    deliberately never imports Torch, Transformers, the student model, or seal
    detection, allowing it to run in a Paddle-specific virtual environment.
    """

    def __init__(self, settings: Settings, renderer: PdfRenderer) -> None:
        self.settings = settings
        self.renderer = renderer
        self._lock = threading.Lock()
        self._loading = False
        self._ready = False
        self._error: str | None = None
        self._classifier: OnnxPageClassifier | None = None
        self._orientation: PaddleOrientationClassifier | None = None
        self._ocr: PaddleOcrEngine | None = None
        self._passport_client: httpx.Client | None = None
        self._passport_executor: ThreadPoolExecutor | None = None
        self._visa_form_detector = None
        self._models: list[ProductionModelStatus] = []

    def initialize(self) -> None:
        if not self.settings.production_ocr_service_enabled or self._ready:
            return
        self._loading = True
        self._error = None
        try:
            from app.assets import validate_assets
            validate_assets(self.settings, group="ocr")
            from app.models.onnx_page_classifier import OnnxPageClassifier

            model_path = self.settings.page_classifier_model_resolved_path
            labels_path = self.settings.page_classifier_labels_resolved_path
            if model_path is None or labels_path is None:
                raise RuntimeError(
                    "PAGE_CLASSIFIER_MODEL_PATH and PAGE_CLASSIFIER_LABELS_PATH are required."
                )
            classifier_device = self.settings.production_ocr_classifier_device
            self._classifier = OnnxPageClassifier(
                model_path=model_path,
                labels_path=labels_path,
                device=classifier_device,
                gpu_device_id=self.settings.ocr_runtime_gpu_device_id,
                allow_cpu_fallback=classifier_device != DevicePreference.CUDA,
            )
            if self.settings.cpu_ocr_engine == "openvino":
                from app.models.openvino_ocr_engine import OpenVinoSplitOcrEngine

                self._ocr = OpenVinoSplitOcrEngine(self.settings)
            elif self.settings.cpu_ocr_engine == "onnxruntime":
                from app.models.onnx_ocr_engine import OnnxSplitOcrEngine

                self._ocr = OnnxSplitOcrEngine(self.settings)
            else:
                from app.models.paddle_ocr_engine import PaddleOcrEngine

                self._ocr = PaddleOcrEngine(
                    self.settings,
                    device_override=DevicePreference.CPU,
                )
            if self.settings.cpu_orientation_onnx_model_path is not None:
                from app.models.onnx_orientation import OnnxOrientationClassifier

                self._orientation = OnnxOrientationClassifier(self.settings)
            else:
                from app.models.paddle_orientation import PaddleOrientationClassifier

                self._orientation = PaddleOrientationClassifier(
                    self.settings,
                    device=self._ocr.effective_device,
                )
            paddle_devices = {
                self._ocr.effective_device,
                self._orientation.effective_device,
            }
            if self.settings.production_require_gpu and any(
                device == "cpu" for device in paddle_devices
            ):
                raise RuntimeError(
                    f"A Paddle production model fell back to CPU: {sorted(paddle_devices)}"
                )
            self._models = [
                ProductionModelStatus(
                    name="page_classifier",
                    loaded=True,
                    device=self._classifier.effective_device,
                    model=str(model_path),
                ),
                ProductionModelStatus(
                    name="orientation",
                    loaded=True,
                    device=self._orientation.effective_device,
                    model=self._orientation.model_name,
                ),
                ProductionModelStatus(
                    name="ocr_detection_recognition",
                    loaded=True,
                    device=self._ocr.effective_device,
                    model=self._ocr.model_name,
                    message="Seal/layout exclusion model is not loaded.",
                ),
            ]
            if self.settings.production_passport_service_enabled:
                timeout_seconds = (
                    self.settings.production_passport_service_timeout_seconds
                )
                self._passport_client = httpx.Client(
                    timeout=httpx.Timeout(
                        timeout_seconds,
                        connect=min(1.0, timeout_seconds),
                    )
                )
                self._passport_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="passport-mrz",
                )
                self._models.append(
                    ProductionModelStatus(
                        name="passport_mrz",
                        loaded=True,
                        device="remote",
                        model=self.settings.production_passport_service_base_url,
                        message="Called only for PASSPORT_FRONT pages; timeout is configured for CPU inference.",
                    )
                )
            if self.settings.production_visa_form_enabled:
                from app.models.onnx_visa_form_detector import OnnxVisaFormDetector

                vf_model = self.settings.resolve_project_path(self.settings.visa_form_model_path)
                self._visa_form_detector = OnnxVisaFormDetector(
                    vf_model,
                    image_size=self.settings.visa_form_image_size,
                    confidence_threshold=self.settings.visa_form_confidence,
                    cpu_threads=self.settings.visa_form_cpu_threads,
                )
                self._models.append(
                    ProductionModelStatus(
                        name="visa_form_detector",
                        loaded=True,
                        device="cpu",
                        model=str(vf_model),
                        message="CPU ONNX YOLO11n detector for VISA_APPLICATION_FORM pages.",
                    )
                )
            if self.settings.production_warmup_models:
                self._warmup()
            self._ready = True
            LOGGER.info(
                "Production OCR runtime is ready; classifier=%s paddle=%s",
                self._classifier.effective_device,
                sorted(paddle_devices),
            )
        except Exception as exc:
            self._error = str(exc)
            self._models = []
            raise
        finally:
            self._loading = False

    def _warmup(self) -> None:
        from PIL import Image

        assert self._classifier is not None
        assert self._orientation is not None
        assert self._ocr is not None
        image = Image.new("RGB", (640, 640), "white")
        try:
            self._classifier.predict_images([image], top_k=1)
            self._orientation.predict_image(image)
            self._ocr.predict_image(image)
        finally:
            image.close()

    def readiness(self) -> ProductionReadinessResponse:
        models = list(self._models)
        ready = self._ready
        error = self._error
        if (
            self.settings.production_passport_service_enabled
            and self._passport_client is not None
        ):
            try:
                ttl = float(getattr(self.settings, "cpu_readiness_cache_seconds", 0.0) or 0.0)
                cached = getattr(self, "_passport_readiness_cache", None)
                remote = None
                if ttl > 0 and cached is not None:
                    cached_at, cached_remote = cached
                    if (time.monotonic() - cached_at) <= ttl:
                        remote = cached_remote
                if remote is None:
                    response = self._passport_client.get(
                        f"{self.settings.production_passport_service_base_url}/readiness",
                        timeout=min(
                            1.0,
                            self.settings.production_passport_service_timeout_seconds,
                        ),
                    )
                    response.raise_for_status()
                    remote = PassportMrzReadinessResponse.model_validate(response.json())
                    if ttl > 0 and remote.ready:
                        self._passport_readiness_cache = (time.monotonic(), remote)
                    else:
                        self._passport_readiness_cache = None
                ready = ready and remote.enabled and remote.ready
                models = [item for item in models if item.name != "passport_mrz"]
                models.append(
                    ProductionModelStatus(
                        name="passport_mrz",
                        loaded=remote.ready,
                        device=remote.recognizer_device,
                        model=remote.recognizer_model,
                        message=remote.error,
                    )
                )
                if not remote.ready:
                    error = remote.error or "Passport MRZ service is not ready."
            except (httpx.HTTPError, TypeError, ValueError) as exc:
                ready = False
                error = f"Passport MRZ service is unavailable: {exc}"
        return ProductionReadinessResponse(
            enabled=self.settings.production_ocr_service_enabled,
            ready=ready,
            loading=self._loading,
            seal_detection_enabled=False,
            models=models,
            error=error,
        )

    def close(self) -> None:
        self._ready = False
        if self._passport_client is not None:
            self._passport_client.close()
            self._passport_client = None
        if self._passport_executor is not None:
            self._passport_executor.shutdown(wait=False, cancel_futures=True)
            self._passport_executor = None

    def _submit_passport_pages(
        self,
        *,
        pages: list[_PreparedPage],
        request_id: str,
    ) -> Future[PassportMrzBatchResponse] | None:
        if (
            not pages
            or self._passport_client is None
            or self._passport_executor is None
        ):
            return None
        return self._passport_executor.submit(
            self._encode_and_read_passport_pages, pages, request_id
        )

    def _encode_and_read_passport_pages(
        self,
        pages: list[_PreparedPage],
        request_id: str,
    ) -> PassportMrzBatchResponse:
        import io

        page_inputs: list[PassportMrzPageInput] = []
        for page in pages:
            if page.image_bytes:
                b64 = base64.b64encode(page.image_bytes).decode("ascii")
            else:
                buf = io.BytesIO()
                page.image.convert("RGB").save(buf, format="JPEG", quality=95)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            page_inputs.append(
                PassportMrzPageInput(page_number=page.page_number, image_base64=b64)
            )
        payload = PassportMrzBatchRequest(request_id=request_id, pages=page_inputs)
        return self._read_passport_pages(payload)

    def _read_passport_pages(
        self, payload: PassportMrzBatchRequest
    ) -> PassportMrzBatchResponse:
        if self._passport_client is None:
            raise RuntimeError("Passport MRZ HTTP client is not initialized.")
        response = self._passport_client.post(
            f"{self.settings.production_passport_service_base_url}/read",
            json=payload.model_dump(mode="json"),
            timeout=self.settings.production_passport_service_timeout_seconds,
        )
        response.raise_for_status()
        return PassportMrzBatchResponse.model_validate(response.json())

    def _acquire_ocr_lock(self) -> bool:
        timeout = getattr(self.settings, "cpu_queue_wait_timeout_seconds", 0.0)
        if timeout and timeout > 0:
            return self._lock.acquire(timeout=timeout)
        return self._lock.acquire(blocking=False)

    def reconstruct(
        self,
        *,
        pdf_path: Path,
        filename: str,
        sha256: str,
        include_kie_inputs: bool = False,
    ) -> ProductionOcrResponse:
        if not self._ready:
            raise ProductionExtractionError(
                self._error or "Production OCR models are not loaded yet."
            )
        if not self._acquire_ocr_lock():
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        try:
            LOGGER.info(
                "OCR pipeline started filename=%r sha256=%s",
                filename,
                sha256[:12],
            )
            result = self._reconstruct_locked(
                pdf_path=pdf_path,
                filename=filename,
                sha256=sha256,
                **({"include_kie_inputs": True} if include_kie_inputs else {}),
            )
            LOGGER.info(
                "OCR pipeline completed filename=%r pages=%d render_ms=%.1f "
                "orientation_ms=%.1f classification_ms=%.1f ocr_ms=%.1f "
                "reconstruction_ms=%.1f total_ms=%.1f",
                filename,
                result.page_count,
                result.timings.render_ms,
                result.timings.orientation_ms,
                result.timings.classification_ms,
                result.timings.ocr_ms,
                result.timings.reconstruction_ms,
                result.timings.total_ms,
            )
            return result
        except Exception:
            LOGGER.exception(
                "OCR pipeline failed filename=%r sha256=%s",
                filename,
                sha256[:12],
            )
            raise
        finally:
            self._lock.release()

    def preview_page_classifications(
        self,
        *,
        pdf_path: Path,
        filename: str,
        sha256: str,
    ) -> ProductionPageClassificationResponse:
        if not self._ready:
            raise ProductionExtractionError(
                self._error or "Production OCR models are not loaded yet."
            )
        if not self._acquire_ocr_lock():
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        try:
            return self._preview_page_classifications_locked(
                pdf_path=pdf_path,
                filename=filename,
                sha256=sha256,
            )
        finally:
            self._lock.release()

    def _preview_page_classifications_locked(
        self,
        *,
        pdf_path: Path,
        filename: str,
        sha256: str,
    ) -> ProductionPageClassificationResponse:
        from app.models.ocr_preprocessing import png_bytes

        assert self._classifier is not None
        assert self._orientation is not None
        total_started = time.perf_counter()

        render_started = time.perf_counter()
        rendered = self.renderer.render(pdf_path)
        render_ms = (time.perf_counter() - render_started) * 1000
        LOGGER.info(
            "OCR stage render filename=%r pages=%d elapsed_ms=%.1f",
            filename,
            len(rendered),
            render_ms,
        )

        prepared_pages: list[_PreparedPage] = []
        try:
            orientation_started = time.perf_counter()
            prepared_pages = self._orient_pages(rendered, include_png_bytes=True)
            orientation_ms = (time.perf_counter() - orientation_started) * 1000
            LOGGER.info(
                "OCR stage orientation filename=%r pages=%d elapsed_ms=%.1f rotations=%s",
                filename,
                len(prepared_pages),
                orientation_ms,
                [page.rotation_angle for page in prepared_pages],
            )

            classification_started = time.perf_counter()
            predictions = self._classify_prepared_pages(prepared_pages, top_k=3)
            classification_ms = (time.perf_counter() - classification_started) * 1000
            LOGGER.info(
                "Classification preview filename=%r pages=%d elapsed_ms=%.1f predictions=%s",
                filename,
                len(predictions),
                classification_ms,
                [
                    f"p{page.page_number}:{prediction.label.value}:{prediction.confidence:.3f}"
                    for page, prediction in zip(prepared_pages, predictions, strict=True)
                ],
            )

            target_types = set(self.settings.production_ocr_page_type_list)
            pages = [
                ProductionPageClassificationPreview(
                    page_number=page.page_number,
                    image_base64=base64.b64encode(
                        page.image_bytes or png_bytes(page.image)
                    ).decode("ascii"),
                    width=page.width,
                    height=page.height,
                    rotation_angle=page.rotation_angle,
                    orientation_confidence=page.orientation_confidence,
                    predicted_type=prediction.label.value,
                    confidence=prediction.confidence,
                    top_predictions=[
                        ProductionPageClassScore(
                            label=item.label.value,
                            confidence=item.confidence,
                        )
                        for item in prediction.top_predictions
                    ],
                    is_extraction_target=prediction.label.value in target_types,
                )
                for page, prediction in zip(prepared_pages, predictions, strict=True)
            ]
        finally:
            for page in prepared_pages:
                page.close()

        total_ms = (time.perf_counter() - total_started) * 1000
        return ProductionPageClassificationResponse(
            filename=filename,
            sha256=sha256,
            page_count=len(rendered),
            target_page_types=self.settings.production_ocr_page_type_list,
            pages=pages,
            timings=ProductionPageClassificationTiming(
                render_ms=round(render_ms, 3),
                orientation_ms=round(orientation_ms, 3),
                classification_ms=round(classification_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    def _reconstruct_locked(
        self,
        *,
        pdf_path: Path,
        filename: str,
        sha256: str,
        include_kie_inputs: bool = False,
    ) -> ProductionOcrResponse:
        assert self._classifier is not None
        assert self._orientation is not None
        assert self._ocr is not None
        total_started = time.perf_counter()
        warnings: list[str] = []
        passport_results: list[PassportMrzPageResult] = []
        passport_mrz_ms = 0.0
        passport_mrz_status = "NOT_REQUESTED"
        reconstructed_text = ""
        reconstruction_ms = 0.0
        page_results: list[ProductionPageResult] = []
        kie_pages: list[KieOcrPage] = []

        two_pass = bool(self.settings.cpu_two_pass_render_enabled)
        if two_pass:
            get_count = getattr(self.renderer, "get_page_count", None)
            if callable(get_count):
                try:
                    if get_count(pdf_path) < int(self.settings.cpu_two_pass_min_pages):
                        two_pass = False
                except Exception:
                    pass
        render_started = time.perf_counter()
        try:
            if two_pass:
                rendered = self.renderer.render(
                    pdf_path,
                    include_png_bytes=False,
                    dpi_override=self.settings.cpu_two_pass_low_dpi,
                )
            else:
                rendered = self.renderer.render(pdf_path, include_png_bytes=False)
        except TypeError:
            two_pass = False
            rendered = self.renderer.render(pdf_path)
        render_ms = (time.perf_counter() - render_started) * 1000
        LOGGER.info(
            "OCR stage render filename=%r pages=%d two_pass=%s elapsed_ms=%.1f",
            filename,
            len(rendered),
            two_pass,
            render_ms,
        )

        prepared_pages: list[_PreparedPage] = []
        try:
            orientation_started = time.perf_counter()
            prepared_pages = self._orient_pages(rendered, include_png_bytes=False)
            orientation_ms = (time.perf_counter() - orientation_started) * 1000
            LOGGER.info(
                "OCR stage orientation filename=%r pages=%d elapsed_ms=%.1f rotations=%s",
                filename,
                len(prepared_pages),
                orientation_ms,
                [page.rotation_angle for page in prepared_pages],
            )

            classification_started = time.perf_counter()
            predictions = self._classify_prepared_pages(prepared_pages, top_k=1)
            classification_ms = (time.perf_counter() - classification_started) * 1000
            LOGGER.info(
                "OCR stage classification filename=%r pages=%d elapsed_ms=%.1f predictions=%s",
                filename,
                len(predictions),
                classification_ms,
                [
                    f"p{page.page_number}:{prediction.label.value}:{prediction.confidence:.3f}"
                    for page, prediction in zip(prepared_pages, predictions, strict=True)
                ],
            )

            passport_types = set(self.settings.production_passport_page_type_list)
            target_types = set(self.settings.production_ocr_page_type_list)
            passport_rows = [
                (page, prediction)
                for page, prediction in zip(prepared_pages, predictions, strict=True)
                if self.settings.production_passport_service_enabled
                and prediction.label.value in passport_types
            ]
            visa_form_rows = [
                (page, prediction)
                for page, prediction in zip(prepared_pages, predictions, strict=True)
                if self._visa_form_detector is not None
                and prediction.label.value == "VISA_APPLICATION_FORM"
            ]
            has_target_page = any(
                prediction.label.value in target_types for prediction in predictions
            )
            fallback_all_pages = (
                bool(prepared_pages)
                and not has_target_page
                and not passport_rows
                and not visa_form_rows
            )

            if two_pass:
                needed_numbers = [
                    page.page_number
                    for page, prediction in zip(prepared_pages, predictions, strict=True)
                    if fallback_all_pages
                    or prediction.label.value in target_types
                    or (
                        self.settings.production_passport_service_enabled
                        and prediction.label.value in passport_types
                    )
                    or (
                        self._visa_form_detector is not None
                        and prediction.label.value == "VISA_APPLICATION_FORM"
                    )
                ]
                if needed_numbers:
                    high_started = time.perf_counter()
                    high_rendered = self.renderer.render(
                        pdf_path,
                        include_png_bytes=False,
                        page_numbers=needed_numbers,
                    )
                    by_page = {p.page_number: p for p in prepared_pages}
                    for hi in high_rendered:
                        target_page = by_page[hi.page_number]
                        src_img = hi.pil_image.convert("RGB")
                        orig_w, orig_h = src_img.size
                        if target_page.rotation_angle:
                            hi_img = src_img.rotate(
                                target_page.rotation_angle, expand=True, fillcolor="white"
                            )
                            src_img.close()
                        else:
                            hi_img = src_img
                        target_page.image.close()
                        target_page.image = hi_img
                        target_page.width, target_page.height = hi_img.size
                        target_page.original_width, target_page.original_height = orig_w, orig_h
                        target_page.content_detection = None
                    render_high_ms = (time.perf_counter() - high_started) * 1000
                    render_ms += render_high_ms
                    LOGGER.info(
                        "OCR stage render-pass2 filename=%r target_pages=%d elapsed_ms=%.1f",
                        filename,
                        len(needed_numbers),
                        render_high_ms,
                    )

            passport_started = time.perf_counter()
            passport_future = self._submit_passport_pages(
                pages=[page for page, _prediction in passport_rows],
                request_id=sha256,
            )
            if passport_rows and passport_future is None:
                passport_mrz_status = "DISABLED"
                warnings.append(
                    "PASSPORT_FRONT page(s) were found, but the passport MRZ service "
                    "is disabled."
                )
            elif passport_future is not None:
                passport_mrz_status = "RUNNING"

            ocr_started = time.perf_counter()
            ocr_pages: list[_OcrPage] = []
            if fallback_all_pages:
                fallback_msg = (
                    "No page matched configured target page types "
                    f"({', '.join(self.settings.production_ocr_page_type_list)}); "
                    f"falling back to OCR on all {len(prepared_pages)} page(s)."
                )
                warnings.append(fallback_msg)
                LOGGER.warning(
                    "OCR stage classification fallback filename=%r pages=%d message=%s",
                    filename,
                    len(prepared_pages),
                    fallback_msg,
                )
            target_rows = [
                (page, prediction)
                for page, prediction in zip(prepared_pages, predictions, strict=True)
                if fallback_all_pages or prediction.label.value in target_types
            ]
            batch_result = None
            if (
                target_rows
                and not self.settings.production_ocr_enable_small_text_upscale
                and not self.settings.production_ocr_enable_refinement
            ):
                from app.services.ocr_batch import recognize_pages_in_memory

                batch_result = recognize_pages_in_memory(
                    [row[0] for row in target_rows],
                    settings=self.settings,
                    ocr=self._ocr,
                    **({"capture_images": True} if include_kie_inputs else {}),
                )
                LOGGER.info(
                    "OCR stage in-memory batch filename=%r pages=%d inference_ms=%.1f",
                    filename,
                    len(target_rows),
                    batch_result.inference_time_ms,
                )
            batch_index_by_page = {
                page.page_number: index
                for index, (page, _prediction) in enumerate(target_rows)
            }
            for page, prediction in zip(prepared_pages, predictions, strict=True):
                page_type = prediction.label.value
                use_ocr = fallback_all_pages or (page_type in target_types)
                use_passport = (
                    self.settings.production_passport_service_enabled
                    and page_type in passport_types
                )
                use_page = use_ocr or use_passport
                tokens: list[OcrTokenPrediction] = []
                page_ocr_ms = 0.0
                if use_ocr:
                    captured = {}
                    if batch_result is not None:
                        batch_index = batch_index_by_page[page.page_number]
                        tokens = batch_result.tokens_by_page[batch_index]
                        page_ocr_ms = batch_result.processing_time_ms_by_page[batch_index]
                        if include_kie_inputs:
                            captured = {
                                "bytes": batch_result.images_by_page[batch_index],
                                "size": batch_result.image_sizes_by_page[batch_index],
                                "crop_box": (
                                    batch_result.crop_boxes_by_page[batch_index]
                                    if batch_result.crop_boxes_by_page
                                    else None
                                ),
                                "scale": (
                                    batch_result.scales_by_page[batch_index]
                                    if batch_result.scales_by_page
                                    else 1.0
                                ),
                            }
                    else:
                        page_ocr_started = time.perf_counter()
                        tokens = self._recognize_page(page, capture=captured) if include_kie_inputs else self._recognize_page(page)
                        page_ocr_ms = (time.perf_counter() - page_ocr_started) * 1000
                    if include_kie_inputs:
                        raw = captured["bytes"]
                        width, height = captured["size"]
                        kie_pages.append(KieOcrPage(
                            page_number=page.page_number, page_type=page_type, width=width, height=height,
                            image_base64=base64.b64encode(raw).decode("ascii"),
                            image_sha256=hashlib.sha256(raw).hexdigest(),
                            tokens=[KieOcrToken(id=f"p{page.page_number}_{t.token_id}", order=t.token_index,
                                               text=t.text, bbox=t.bbox, confidence=t.confidence) for t in tokens],
                            original_width=page.original_width or page.width,
                            original_height=page.original_height or page.height,
                            rotation_angle=page.rotation_angle,
                            crop_box=captured.get("crop_box"),
                            scale=float(captured.get("scale", 1.0)),
                        ))
                    ocr_pages.append(
                        _OcrPage(prepared=page, page_type=page_type, tokens=tokens)
                    )
                    LOGGER.info(
                        "OCR stage page filename=%r page=%d type=%s target=%s "
                        "tokens=%d elapsed_ms=%.1f",
                        filename,
                        page.page_number,
                        page_type,
                        "fallback" if fallback_all_pages else "true",
                        len(tokens),
                        page_ocr_ms,
                    )
                else:
                    LOGGER.info(
                        "OCR stage page filename=%r page=%d type=%s target=%s "
                        "tokens=0 elapsed_ms=0",
                        filename,
                        page.page_number,
                        page_type,
                        "passport" if use_passport else "false",
                    )
                if prediction.confidence < self.settings.low_confidence_threshold:
                    warnings.append(
                        f"Page {page.page_number} classification confidence "
                        f"{prediction.confidence:.3f} is below "
                        f"{self.settings.low_confidence_threshold:.3f}."
                    )
                page_results.append(
                    ProductionPageResult(
                        page_number=page.page_number,
                        rotation_angle=page.rotation_angle,
                        orientation_confidence=page.orientation_confidence,
                        page_type=page_type,
                        classification_confidence=prediction.confidence,
                        used_for_extraction=use_page,
                        ocr_token_count=len(tokens),
                        ocr_processing_time_ms=round(page_ocr_ms, 3),
                    )
                )
            ocr_ms = (time.perf_counter() - ocr_started) * 1000
            LOGGER.info(
                "OCR stage recognition filename=%r target_pages=%d elapsed_ms=%.1f",
                filename,
                len(ocr_pages),
                ocr_ms,
            )

            # Overlap Visa Form reading right after Note OCR while Passport MRZ (:18007) runs in parallel
            visa_form_results = []
            if visa_form_rows:
                vf_started = time.perf_counter()
                visa_form_results = self._read_visa_form_pages(visa_form_rows)
                vf_ms = (time.perf_counter() - vf_started) * 1000
                vf_page_nums = {r.page_number for r in visa_form_results}
                for pr in page_results:
                    if pr.page_number in vf_page_nums:
                        pr.used_for_extraction = True
                LOGGER.info(
                    "Visa form CPU ONNX stage filename=%r pages=%d elapsed_ms=%.1f",
                    filename,
                    len(visa_form_results),
                    vf_ms,
                )

            if passport_future is not None:
                timeout_seconds = (
                    self.settings.production_passport_service_timeout_seconds
                )
                elapsed_seconds = time.perf_counter() - passport_started
                remaining_seconds = max(0.0, timeout_seconds - elapsed_seconds)
                try:
                    passport_response = passport_future.result(
                        timeout=remaining_seconds
                    )
                    passport_results = passport_response.pages
                    # Project MRZ bbox back to unrotated original PDF page coordinates
                    from app.services.kie_output import unproject_bbox_to_original

                    passport_page_map = {p.page_number: p for p, _ in passport_rows}
                    for pr in passport_results:
                        ppage = passport_page_map.get(pr.page_number)
                        if ppage is None:
                            continue
                        orig_w = int(ppage.original_width or ppage.width)
                        orig_h = int(ppage.original_height or ppage.height)
                        if pr.mrz_bbox and len(pr.mrz_bbox) == 4 and ppage.rotation_angle:
                            pr.mrz_bbox = unproject_bbox_to_original(
                                pr.mrz_bbox,
                                original_width=orig_w,
                                original_height=orig_h,
                                rotation_angle=ppage.rotation_angle,
                            )
                        pr.page_width = orig_w
                        pr.page_height = orig_h
                    passport_mrz_status = "COMPLETED"
                except (TimeoutError, httpx.TimeoutException):
                    passport_mrz_status = "TIMEOUT"
                    passport_future.cancel()
                    warnings.append(
                        "Passport MRZ service exceeded the 5-second batch timeout; "
                        "the partial non-passport result was retained."
                    )
                    LOGGER.warning(
                        "Passport MRZ timed out filename=%r pages=%d timeout_seconds=%.1f",
                        filename,
                        len(passport_rows),
                        timeout_seconds,
                    )
                except (httpx.HTTPError, RuntimeError, TypeError, ValueError) as exc:
                    passport_mrz_status = "ERROR"
                    warnings.append(
                        f"Passport MRZ service failed; partial result retained: {exc}"
                    )
                    LOGGER.warning(
                        "Passport MRZ failed filename=%r pages=%d error=%s",
                        filename,
                        len(passport_rows),
                        exc,
                    )
                passport_mrz_ms = (time.perf_counter() - passport_started) * 1000
                LOGGER.info(
                    "Passport MRZ stage filename=%r pages=%d status=%s elapsed_ms=%.1f",
                    filename,
                    len(passport_rows),
                    passport_mrz_status,
                    passport_mrz_ms,
                )

            if not ocr_pages and not passport_rows and not visa_form_rows:
                raise ProductionExtractionError(
                    "No page was classified as an OCR/extraction target."
                )
            if ocr_pages and not any(page.tokens for page in ocr_pages):
                raise ProductionExtractionError("OCR returned no usable text tokens.")

            if ocr_pages:
                reconstruction_started = time.perf_counter()
                reconstruction_inputs = [
                    PageReconstructionInput(
                        page_id=f"page_{page.prepared.page_number}",
                        page_number=page.prepared.page_number,
                        page_type=page.page_type,
                        page_role="NOTE",
                        tokens=tuple(
                            ReconstructionToken(
                                id=f"p{page.prepared.page_number}_{token.token_id}",
                                text=token.text,
                                bbox=token.bbox,
                                order=token.token_index,
                            )
                            for token in page.tokens
                        ),
                    )
                    for page in ocr_pages
                ]
                reconstructed_text, reconstruction_results = reconstruct_case(
                    reconstruction_inputs,
                    tolerance_ratio=self.settings.text_reconstruction_line_tolerance,
                )
                reconstruction_ms = (
                    time.perf_counter() - reconstruction_started
                ) * 1000
                LOGGER.info(
                    "OCR stage reconstruction filename=%r chars=%d elapsed_ms=%.1f",
                    filename,
                    len(reconstructed_text),
                    reconstruction_ms,
                )
                for result in reconstruction_results:
                    warnings.extend(result.warnings)
        finally:
            for page in prepared_pages:
                page.close()

        total_ms = (time.perf_counter() - total_started) * 1000
        return ProductionOcrResponse(
            filename=filename,
            sha256=sha256,
            page_count=len(rendered),
            reconstructed_text=reconstructed_text,
            passport_results=passport_results,
            visa_form_results=visa_form_results,
            pages=page_results,
            timings=ProductionOcrTiming(
                render_ms=round(render_ms, 3),
                orientation_ms=round(orientation_ms, 3),
                classification_ms=round(classification_ms, 3),
                ocr_ms=round(ocr_ms, 3),
                reconstruction_ms=round(reconstruction_ms, 3),
                passport_mrz_ms=round(passport_mrz_ms, 3),
                passport_mrz_status=passport_mrz_status,
                total_ms=round(total_ms, 3),
            ),
            warnings=list(dict.fromkeys(warnings)),
            kie_pages=kie_pages,
        )

    def _classify_prepared_pages(
        self,
        prepared_pages: list[_PreparedPage],
        *,
        top_k: int = 1,
        low_confidence_threshold: float = 0.80,
    ) -> list[Any]:
        assert self._classifier is not None
        predictions = list(
            self._classifier.predict_images(
                [page.image for page in prepared_pages], top_k=top_k
            )
        )
        # Landscape diplomatic notes/tables rotated 90/270 deg by doc_ori can drop in
        # classifier confidence because the page classifier was trained on unrotated PDF pages.
        # When a rotated page has low confidence, also classify the unrotated image and keep
        # whichever prediction is more confident.
        fallback_indices = [
            idx
            for idx, (page, pred) in enumerate(zip(prepared_pages, predictions, strict=True))
            if page.rotation_angle and pred.confidence < low_confidence_threshold
        ]
        if fallback_indices:
            unrotated_images = []
            try:
                for idx in fallback_indices:
                    page = prepared_pages[idx]
                    unrotated_images.append(
                        page.image.rotate(
                            -page.rotation_angle, expand=True, fillcolor="white"
                        )
                    )
                unrotated_preds = self._classifier.predict_images(
                    unrotated_images, top_k=top_k
                )
                for idx, unrot_pred in zip(fallback_indices, unrotated_preds, strict=True):
                    if unrot_pred.confidence > predictions[idx].confidence:
                        LOGGER.info(
                            "Page %d rotated=%d low-confidence classifier fallback: %s(%.3f) -> %s(%.3f)",
                            prepared_pages[idx].page_number,
                            prepared_pages[idx].rotation_angle,
                            predictions[idx].label.value,
                            predictions[idx].confidence,
                            unrot_pred.label.value,
                            unrot_pred.confidence,
                        )
                        predictions[idx] = unrot_pred
            finally:
                for img in unrotated_images:
                    img.close()
        return predictions

    def _orient_pages(
        self,
        pages: list[RenderedPage],
        *,
        include_png_bytes: bool = False,
    ) -> list[_PreparedPage]:
        from app.models.ocr_preprocessing import (
            load_rgb_bytes,
            orientation_probe,
            png_bytes,
        )

        assert self._orientation is not None
        output: list[_PreparedPage] = []
        predict_batch = getattr(self._orientation, "predict_images", None)
        if callable(predict_batch):
            sources = [
                (
                    page.pil_image.convert("RGB")
                    if page.pil_image is not None
                    else load_rgb_bytes(page.image_bytes)
                )
                for page in pages
            ]
            preds = predict_batch(sources)
            for page, source, prediction in zip(pages, sources, preds, strict=True):
                orig_w, orig_h = source.size
                if prediction.angle:
                    rotated = source.rotate(prediction.angle, expand=True, fillcolor="white")
                    source.close()
                    encoded_bytes = png_bytes(rotated) if include_png_bytes else None
                else:
                    rotated = source
                    encoded_bytes = (
                        (page.image_bytes or png_bytes(rotated))
                        if include_png_bytes
                        else None
                    )
                width, height = rotated.size
                output.append(
                    _PreparedPage(
                        page_number=page.page_number,
                        image=rotated,
                        image_bytes=encoded_bytes,
                        width=width,
                        height=height,
                        rotation_angle=prediction.angle,
                        orientation_confidence=prediction.confidence,
                        content_detection=None,
                        original_width=orig_w,
                        original_height=orig_h,
                    )
                )
            return output

        for page in pages:
            source = (
                page.pil_image.convert("RGB")
                if page.pil_image is not None
                else load_rgb_bytes(page.image_bytes)
            )
            probe, detection = orientation_probe(
                source,
                thumbnail_max_side=self.settings.ocr_content_thumbnail_max_side,
                padding_ratio=self.settings.ocr_content_padding_ratio,
                min_components=self.settings.ocr_content_min_components,
                min_content_area_ratio=self.settings.ocr_content_min_area_ratio,
                max_crop_area_ratio=self.settings.ocr_content_max_crop_area_ratio,
            )
            prediction = self._orientation.predict_image(probe)
            probe.close()
            orig_w, orig_h = source.size
            if prediction.angle:
                rotated = source.rotate(prediction.angle, expand=True, fillcolor="white")
                source.close()
                encoded_bytes = png_bytes(rotated) if include_png_bytes else None
                cached_detection = None
            else:
                rotated = source
                encoded_bytes = (
                    (page.image_bytes or png_bytes(rotated))
                    if include_png_bytes
                    else None
                )
                cached_detection = detection
            width, height = rotated.size
            output.append(
                _PreparedPage(
                    page_number=page.page_number,
                    image=rotated,
                    image_bytes=encoded_bytes,
                    width=width,
                    height=height,
                    rotation_angle=prediction.angle,
                    orientation_confidence=prediction.confidence,
                    content_detection=cached_detection,
                    original_width=orig_w,
                    original_height=orig_h,
                )
            )
        return output

    def _recognize_page(self, page: _PreparedPage, *, capture: dict | None = None) -> list[OcrTokenPrediction]:
        from app.models.ocr_preprocessing import (
            ocr_quality_score,
            prepare_ocr_image,
            recommended_upscale,
        )
        from app.models.ocr_region_refinement import refine_ocr_tokens

        assert self._ocr is not None
        prepare_kwargs = {
            "rotation": 0,
            "enable_content_crop": self.settings.ocr_enable_content_crop,
            "thumbnail_max_side": self.settings.ocr_content_thumbnail_max_side,
            "padding_ratio": self.settings.ocr_content_padding_ratio,
            "min_components": self.settings.ocr_content_min_components,
            "min_content_area_ratio": self.settings.ocr_content_min_area_ratio,
            "max_crop_area_ratio": self.settings.ocr_content_max_crop_area_ratio,
            "max_processed_side": self.settings.ocr_upscale_max_processed_side,
            "precomputed_detection": page.content_detection,
        }
        selected = prepare_ocr_image(page.image, scale=1.0, **prepare_kwargs)
        tokens = self._ocr.predict_image(selected.image)
        selected_score = ocr_quality_score(tokens)
        if self.settings.production_ocr_enable_small_text_upscale:
            scale = recommended_upscale(
                tokens,
                target_text_height=self.settings.ocr_upscale_target_text_height,
                max_factor=self.settings.ocr_upscale_max_factor,
            )
            if scale > 1.05:
                upscaled = prepare_ocr_image(page.image, scale=scale, **prepare_kwargs)
                upscaled_tokens = self._ocr.predict_image(upscaled.image)
                if ocr_quality_score(upscaled_tokens) >= selected_score - 0.05:
                    selected.image.close()
                    selected = upscaled
                    tokens = upscaled_tokens
                else:
                    upscaled.image.close()
        if self.settings.production_ocr_enable_refinement and tokens:
            with tempfile.TemporaryDirectory(prefix="production-ocr-refine-") as refine_dir:
                refinement = refine_ocr_tokens(
                    selected.image,
                    tokens,
                    temp_dir=Path(refine_dir),
                    predict_many=self._ocr.predict_refinement_many,
                    scales=self.settings.ocr_refinement_scale_list,
                    confidence_threshold=self.settings.ocr_refinement_confidence_threshold,
                    candidate_min_confidence=self.settings.ocr_refinement_candidate_min_confidence,
                    agreement_similarity=self.settings.ocr_refinement_agreement_similarity,
                    min_confidence_gain=self.settings.ocr_refinement_min_confidence_gain,
                    max_regions=self.settings.ocr_refinement_max_regions,
                    max_seconds=self.settings.ocr_refinement_max_seconds,
                    padding_ratio=self.settings.ocr_refinement_padding_ratio,
                    max_crop_side=self.settings.ocr_refinement_max_crop_side,
                    protect_digits=self.settings.ocr_refinement_protect_digits,
                    version=self.settings.ocr_refinement_version,
                )
                tokens = refinement.tokens
        try:
            if capture is not None:
                from app.services.ocr_batch import _encode_kie_image
                capture.update({
                    "bytes": _encode_kie_image(selected.image),
                    "size": selected.image.size,
                    "crop_box": getattr(selected, "crop_box", None),
                    "scale": float(getattr(selected, "scale", 1.0)),
                })
        finally:
            selected.image.close()
        return tokens

    def ocr_image_bytes(self, image_bytes: bytes):
        """Fast single-image OCR (for cropped fields) skipping classifier, orientation, and MRZ."""
        import io
        from PIL import Image
        from app.schemas.production_extraction import InternalImageOcrResponse

        if not self._ready or self._ocr is None:
            raise ProductionExtractionError(
                self._error or "Production OCR models are not loaded yet."
            )
        if not self._acquire_ocr_lock():
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        started = time.perf_counter()
        try:
            try:
                raw_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            except Exception as exc:
                raise DocumentValidationError(f"Invalid image content: {exc}") from exc
            try:
                w, h = raw_img.size
                # Keep natural crop (matching visa-form crop OCR); only upscale truly tiny crops
                if 0 < h < 36:
                    scale = min(2.0, 36.0 / float(h))
                    work_img = raw_img.resize(
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        Image.Resampling.LANCZOS,
                    )
                else:
                    work_img = raw_img
                try:
                    tokens = self._ocr.predict_image(work_img)
                finally:
                    if work_img is not raw_img:
                        work_img.close()
            finally:
                raw_img.close()

            ordered = sorted(
                tokens,
                key=lambda t: (
                    round(((t.bbox[1] + t.bbox[3]) / 2.0) / max(10.0, (t.bbox[3] - t.bbox[1]) * 0.6)),
                    t.bbox[0],
                ),
            )
            texts = [" ".join(str(t.text).split()) for t in ordered if str(t.text).strip()]
            raw_text = " ".join(texts).strip()
            avg_conf = (
                sum(float(t.confidence) for t in ordered) / len(ordered)
                if ordered
                else 0.0
            )
            return InternalImageOcrResponse(
                raw_text=raw_text,
                confidence=round(avg_conf, 4),
                token_count=len(ordered),
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
            )
        finally:
            self._lock.release()

    def extract_visa_forms(
        self,
        *,
        pdf_path: Path,
        filename: str,
    ):
        """Render, orient, classify, and read all 19 fields on VISA_APPLICATION_FORM pages."""
        if not self._ready:
            raise ProductionExtractionError(
                self._error or "Production OCR models are not loaded yet."
            )
        if self._visa_form_detector is None:
            raise ProductionExtractionError("Visa-form detector model is not loaded.")
        if not self._acquire_ocr_lock():
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        try:
            return self._extract_visa_forms_locked(pdf_path=pdf_path, filename=filename)
        finally:
            self._lock.release()

    def _extract_visa_forms_locked(
        self,
        *,
        pdf_path: Path,
        filename: str,
    ):
        from app.schemas.visa_form_reading import (
            InternalVisaFormPageResult,
            InternalVisaFormResponse,
        )

        assert self._classifier is not None
        assert self._orientation is not None
        assert self._visa_form_detector is not None
        total_started = time.perf_counter()

        rendered = self.renderer.render(pdf_path)
        prepared_pages: list[_PreparedPage] = []
        try:
            prepared_pages = self._orient_pages(rendered, include_png_bytes=False)
            predictions = self._classify_prepared_pages(prepared_pages, top_k=3)

            visa_form_rows = [
                (page, prediction)
                for page, prediction in zip(prepared_pages, predictions, strict=True)
                if prediction.label.value == "VISA_APPLICATION_FORM"
            ]
            readings_by_page = {}
            if visa_form_rows:
                for reading in self._read_visa_form_pages(visa_form_rows, all_fields=True):
                    readings_by_page[reading.page_number] = reading

            pages_out: list[InternalVisaFormPageResult] = []
            for page, prediction in zip(prepared_pages, predictions, strict=True):
                is_vf = prediction.label.value == "VISA_APPLICATION_FORM"
                pages_out.append(
                    InternalVisaFormPageResult(
                        page_number=page.page_number,
                        page_type=prediction.label.value,
                        classification_confidence=round(float(prediction.confidence), 4),
                        rotation_angle=int(page.rotation_angle) % 360,
                        is_visa_form=is_vf,
                        page_width=page.width,
                        page_height=page.height,
                        reading=readings_by_page.get(page.page_number) if is_vf else None,
                    )
                )

            elapsed_ms = round((time.perf_counter() - total_started) * 1000.0, 2)
            return InternalVisaFormResponse(
                filename=filename,
                page_count=len(pages_out),
                visa_form_page_count=len(readings_by_page),
                elapsed_ms=elapsed_ms,
                pages=pages_out,
            )
        finally:
            for page in prepared_pages:
                try:
                    page.image.close()
                except Exception:
                    pass
            for page in rendered:
                try:
                    page.image.close()
                except Exception:
                    pass

    def _read_visa_form_pages(self, visa_form_rows, *, all_fields: bool = False):
        """Run CPU ONNX YOLO11n + parallel OCR on VISA_APPLICATION_FORM pages."""
        from PIL import Image
        from app.schemas.visa_form_reading import (
            VISA_FORM_FIELD_CODES,
            VisaFormFieldReading,
            VisaFormPageReading,
            VisaFormToken,
        )
        from app.services.multi_source_aggregation import VISA_FORM_TO_APPLICANT_FIELD

        assert self._visa_form_detector is not None and self._ocr is not None
        results: list[VisaFormPageReading] = []
        pad = int(self.settings.visa_form_crop_padding)
        mapped_codes = set(VISA_FORM_FIELD_CODES) if all_fields else set(VISA_FORM_TO_APPLICANT_FIELD.keys())

        crops: list[Any] = []
        owners: list[tuple[VisaFormPageReading, Any, list[int]]] = []
        try:
            for page, _prediction in visa_form_rows:
                img = page.image
                detections = self._visa_form_detector.predict_image(img)
                page_reading = VisaFormPageReading(
                    page_number=page.page_number,
                    page_width=img.width,
                    page_height=img.height,
                )
                detected_codes: set[str] = set()
                for det in detections:
                    detected_codes.add(det.field_code)
                    if det.field_code not in mapped_codes:
                        continue
                    x1, y1, x2, y2 = det.bbox
                    crop_box = [
                        max(0, x1 - pad),
                        max(0, y1 - pad),
                        min(img.width, x2 + pad),
                        min(img.height, y2 + pad),
                    ]
                    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                        continue
                    crop = img.crop(tuple(crop_box))
                    cw, ch = crop.size
                    # Keep natural crop (matching GPU visa_form_reading.py); only upscale truly tiny crops
                    if 0 < ch < 36:
                        sc = min(2.0, 36.0 / float(ch))
                        work = crop.resize(
                            (max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))),
                            Image.Resampling.LANCZOS,
                        )
                        crop.close()
                        crop = work
                    crops.append(crop)
                    owners.append((page_reading, det, crop_box))
                page_reading.missing_fields = sorted(
                    set(VISA_FORM_FIELD_CODES) - detected_codes
                )
                results.append(page_reading)

            if crops:
                predict_batch = getattr(self._ocr, "predict_images", None)
                if callable(predict_batch):
                    token_batches = predict_batch(crops)
                else:
                    token_batches = [self._ocr.predict_image(c) for c in crops]

                for (page_reading, det, crop_box), tokens in zip(
                    owners, token_batches, strict=True
                ):
                    ordered = sorted(
                        tokens,
                        key=lambda t: (
                            round(
                                ((t.bbox[1] + t.bbox[3]) / 2.0)
                                / max(10.0, (t.bbox[3] - t.bbox[1]) * 0.6)
                            ),
                            t.bbox[0],
                        ),
                    )
                    raw_text = " ".join(
                        " ".join(str(t.text).split())
                        for t in ordered
                        if str(t.text).strip()
                    ).strip()
                    page_reading.fields.append(
                        VisaFormFieldReading(
                            field_code=det.field_code,
                            bbox=det.bbox,
                            crop_bbox=crop_box,
                            detector_confidence=det.confidence,
                            raw_text=raw_text,
                            tokens=[
                                VisaFormToken(
                                    text=str(t.text),
                                    confidence=float(t.confidence),
                                    bbox=[
                                        crop_box[0] + int(t.bbox[0]),
                                        crop_box[1] + int(t.bbox[1]),
                                        crop_box[0] + int(t.bbox[2]),
                                        crop_box[1] + int(t.bbox[3]),
                                    ],
                                )
                                for t in ordered
                            ],
                        )
                    )
        finally:
            for c in crops:
                c.close()
        return results
