from __future__ import annotations
import logging
import threading
import time
from pathlib import Path
from uuid import uuid4
from typing import Any
import httpx
from app.core.config import Settings
from app.schemas.production_extraction import (
    ProductionCatalogMappingReport, ProductionExtractionResponse, ProductionModelStatus,
    ProductionOcrResponse, ProductionPageClassificationResponse, ProductionReadinessResponse,
    ProductionTiming,
)
from app.schemas.student_extraction import student_target_to_compact_document
from app.services.exceptions import ProductionExtractionError
from app.services.multi_source_aggregation import build_multi_source_output
from app.services.pdf_renderer import PdfRenderer
from app.services.cpu_student import CpuStudentRuntime as _StudentRuntime
from app.services.cpu_student import LlamaServerStudentRuntime
LOGGER = logging.getLogger(__name__)

class ProductionExtractionService:
    """CPU-only split pipeline; one active extraction per API process."""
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
        self._student: _StudentRuntime | None = None
        self._kie = None
        self._http_client: httpx.Client | None = None
        self._models: list[ProductionModelStatus] = []
        from app.services.business_catalog import BusinessCatalogMapper

        self._catalog_mapper = BusinessCatalogMapper.from_settings(settings)

    def _map_business_catalogs(
        self, compact_output: dict[str, Any]
    ) -> tuple[dict[str, Any], ProductionCatalogMappingReport, list[str]]:
        mapped_output, decisions = self._catalog_mapper.map_student_target(compact_output)
        unmapped = [
            decision
            for decision in decisions
            if decision.status == "UNMAPPED"
            and decision.raw_value is not None
            and decision.canonical_value is None
        ]
        warnings = [
            "Catalog mapping could not normalize "
            f"{decision.field}={decision.raw_value!r}"
            + (
                f" for applicant {decision.applicant_index}."
                if decision.applicant_index is not None
                else "."
            )
            for decision in unmapped
        ]
        report = ProductionCatalogMappingReport(
            catalog_version=self._catalog_mapper.version,
            entries=[decision.as_dict() for decision in decisions],
            unmapped_count=len(unmapped),
        )
        return mapped_output, report, warnings

    def readiness(self) -> ProductionReadinessResponse:
        if (
            self.settings.production_extraction_enabled
            and self.settings.production_split_runtime
            and self._ready
        ):
            try:
                remote = self._remote_ocr_readiness()
            except (httpx.HTTPError, RuntimeError, TypeError, ValueError) as exc:
                return ProductionReadinessResponse(
                    enabled=True,
                    ready=False,
                    loading=self._loading,
                    seal_detection_enabled=False,
                    models=self._models,
                    error=f"OCR service is unavailable: {exc}",
                )
            return ProductionReadinessResponse(
                enabled=True,
                ready=remote.ready,
                loading=self._loading or remote.loading,
                seal_detection_enabled=False,
                models=[*remote.models, *self._models],
                error=(
                    remote.error
                    or (None if remote.ready else "Private OCR service is not ready.")
                ),
            )
        return ProductionReadinessResponse(
            enabled=self.settings.production_extraction_enabled,
            ready=self._ready,
            loading=self._loading,
            seal_detection_enabled=False,
            models=self._models,
            error=self._error,
        )

    def close(self) -> None:
        # Framework runtimes own their native resources.  Dropping references
        # lets process shutdown release CUDA contexts without unsafe ad-hoc
        # destruction while another native finalizer may still be running.
        self._ready = False
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None
        self._kie = None

    def _remote_ocr_readiness(self) -> ProductionReadinessResponse:
        if self._http_client is None:
            raise RuntimeError("OCR HTTP client has not been initialized.")
        ttl = float(getattr(self.settings, "cpu_readiness_cache_seconds", 0.0) or 0.0)
        cached = getattr(self, "_ocr_readiness_cache", None)
        if ttl > 0 and cached is not None:
            cached_at, cached_resp = cached
            if (time.monotonic() - cached_at) <= ttl:
                return cached_resp
        response = self._http_client.get(
            f"{self.settings.production_ocr_service_base_url}/readiness",
            timeout=min(5.0, self.settings.production_ocr_service_timeout_seconds),
        )
        response.raise_for_status()
        parsed = ProductionReadinessResponse.model_validate(response.json())
        if ttl > 0 and parsed.ready:
            self._ocr_readiness_cache = (time.monotonic(), parsed)
        else:
            self._ocr_readiness_cache = None
        return parsed

    def preview_page_classifications(
        self,
        *,
        pdf_path: Path,
        filename: str,
        sha256: str,
    ) -> ProductionPageClassificationResponse:
        if not self._ready:
            raise ProductionExtractionError(
                self._error or "Production extraction models are not loaded yet."
            )
        if not self.settings.production_split_runtime:
            raise ProductionExtractionError(
                "Page classification preview requires the split OCR runtime."
            )
        if self._http_client is None:
            raise ProductionExtractionError("OCR HTTP client has not been initialized.")

        try:
            with pdf_path.open("rb") as source:
                response = self._http_client.post(
                    f"{self.settings.production_ocr_service_base_url}/page-classifications",
                    files={"file": (filename, source, "application/pdf")},
                )
        except httpx.HTTPError as exc:
            raise ProductionExtractionError(f"OCR service request failed: {exc}") from exc
        if response.status_code == 429:
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except (TypeError, ValueError):
                detail = response.text
            raise ProductionExtractionError(
                f"OCR service returned HTTP {response.status_code}: "
                f"{detail or 'unknown error'}"
            )
        try:
            result = ProductionPageClassificationResponse.model_validate(response.json())
        except (TypeError, ValueError) as exc:
            raise ProductionExtractionError(
                f"OCR service returned an invalid classification response: {exc}"
            ) from exc
        if result.sha256 != sha256:
            raise ProductionExtractionError(
                "OCR service response SHA-256 does not match the uploaded PDF."
            )
        return result

    def _extract_split_locked(
        self,
        *,
        pdf_path: Path,
        filename: str,
        sha256: str,
    ) -> ProductionExtractionResponse:
        runtime = self._kie if self.settings.cpu_extraction_engine in {"ser_re", "ser_pointer"} else self._student
        if self._http_client is None or runtime is None:
            raise ProductionExtractionError("Split production runtime is not initialized.")
        total_started = time.perf_counter()
        request_id = str(uuid4())
        LOGGER.info(
            "Extraction pipeline started request_id=%s filename=%r sha256=%s",
            request_id,
            filename,
            sha256[:12],
        )
        ocr_request_started = time.perf_counter()
        try:
            with pdf_path.open("rb") as source:
                response = self._http_client.post(
                    f"{self.settings.production_ocr_service_base_url}/reconstruct",
                    files={"file": (filename, source, "application/pdf")},
                    **({"params": {"include_kie_inputs": "true"}} if self.settings.cpu_extraction_engine in {"ser_re", "ser_pointer"} else {}),
                )
        except httpx.HTTPError as exc:
            LOGGER.exception(
                "Extraction OCR request failed request_id=%s filename=%r",
                request_id,
                filename,
            )
            raise ProductionExtractionError(f"OCR service request failed: {exc}") from exc
        ocr_round_trip_ms = (time.perf_counter() - ocr_request_started) * 1000
        if response.status_code == 429:
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except (TypeError, ValueError):
                detail = response.text
            LOGGER.error(
                "Extraction OCR response failed request_id=%s filename=%r status=%d "
                "round_trip_ms=%.1f detail=%s",
                request_id,
                filename,
                response.status_code,
                ocr_round_trip_ms,
                detail,
            )
            raise ProductionExtractionError(
                f"OCR service returned HTTP {response.status_code}: "
                f"{detail or 'unknown error'}"
            )
        try:
            ocr_result = ProductionOcrResponse.model_validate(response.json())
        except (TypeError, ValueError) as exc:
            raise ProductionExtractionError(
                f"OCR service returned an invalid response: {exc}"
            ) from exc
        if ocr_result.sha256 != sha256:
            raise ProductionExtractionError(
                "OCR service response SHA-256 does not match the uploaded PDF."
            )

        LOGGER.info(
            "Extraction OCR completed request_id=%s filename=%r pages=%d chars=%d "
            "round_trip_ms=%.1f internal_total_ms=%.1f",
            request_id,
            filename,
            ocr_result.page_count,
            len(ocr_result.reconstructed_text),
            ocr_round_trip_ms,
            ocr_result.timings.total_ms,
        )
        if self.settings.cpu_extraction_engine in {"ser_re", "ser_pointer"}:
            return self._extract_kie_response(ocr_result, request_id, filename, sha256, total_started)
        if ocr_result.reconstructed_text.strip():
            compact_output, generated_tokens, extraction_ms = self._student.generate(
                ocr_result.reconstructed_text
            )
        else:
            compact_output = {
                "n": {"no": None, "snd": None, "rt": None},
                "a": [],
            }
            generated_tokens = 0
            extraction_ms = 0.0
        LOGGER.info(
            "Extraction student completed request_id=%s filename=%r generated_tokens=%d "
            "elapsed_ms=%.1f",
            request_id,
            filename,
            generated_tokens,
            extraction_ms,
        )
        compact_output = _StudentRuntime._normalize_target(compact_output)
        mapped_output, catalog_mapping, catalog_warnings = self._map_business_catalogs(
            compact_output
        )
        extraction = student_target_to_compact_document(
            mapped_output,
            case_id=request_id,
            document_id=request_id,
        )
        multi_source_output = build_multi_source_output(
            mapped_output,
            ocr_result.passport_results,
            self._catalog_mapper,
            visa_form_results=ocr_result.visa_form_results,
            format_dates_dmy=self.settings.cpu_date_prefer_dmy,
        )
        total_ms = (time.perf_counter() - total_started) * 1000
        LOGGER.info(
            "Extraction pipeline completed request_id=%s filename=%r applicants=%d "
            "total_ms=%.1f",
            request_id,
            filename,
            len(extraction.applicants),
            total_ms,
        )
        from app.services.kie_output import grounded_from_multi_value

        warnings_list = list(dict.fromkeys([*ocr_result.warnings, *catalog_warnings]))
        return ProductionExtractionResponse(
            request_id=request_id,
            filename=filename,
            sha256=sha256,
            page_count=ocr_result.page_count,
            extraction=extraction,
            compact_model_output=compact_output,
            catalog_mapped_output=mapped_output,
            catalog_mapping=catalog_mapping,
            multi_source_output=multi_source_output,
            grounded_output=grounded_from_multi_value(
                multi_source_output, engine="llm", fallback_used=False, warnings=warnings_list
            ),
            passport_results=ocr_result.passport_results,
            reconstructed_text=(
                ocr_result.reconstructed_text
                if self.settings.production_include_reconstructed_text
                else None
            ),
            pages=ocr_result.pages,
            timings=ProductionTiming(
                render_ms=ocr_result.timings.render_ms,
                orientation_ms=ocr_result.timings.orientation_ms,
                classification_ms=ocr_result.timings.classification_ms,
                ocr_ms=ocr_result.timings.ocr_ms,
                reconstruction_ms=ocr_result.timings.reconstruction_ms,
                passport_mrz_ms=ocr_result.timings.passport_mrz_ms,
                passport_mrz_status=ocr_result.timings.passport_mrz_status,
                extraction_ms=round(extraction_ms, 3),
                total_ms=round(total_ms, 3),
            ),
            warnings=warnings_list,
        )

    def _should_fallback_to_llm(self, result, ocr_result) -> list[str]:
        if not self.settings.cpu_kie_llm_fallback_enabled or self._student is None:
            return []
        reasons: list[str] = []
        if self.settings.cpu_kie_llm_fallback_on_unresolved and result.debug.get("unresolved"):
            reasons.append(f"unresolved={len(result.debug['unresolved'])}")
        if (
            self.settings.cpu_kie_llm_fallback_on_no_applicant
            and not result.output.applicants
            and any(
                "FULL_NAME" in e.get("labels", [])
                for e in result.debug.get("entities", [])
            )
        ):
            reasons.append("no_applicant_found")
        if self.settings.cpu_kie_llm_fallback_on_mrz_mismatch:
            mrz_found = sum(1 for p in ocr_result.passport_results if p.found)
            if mrz_found > 0 and len(result.output.applicants) != mrz_found:
                reasons.append(
                    f"mrz_mismatch(ser_re={len(result.output.applicants)},mrz={mrz_found})"
                )
        return reasons

    def _extract_kie_response(self, ocr_result, request_id, filename, sha256, total_started):
        from app.services.kie_output import grounded_from_multi_value

        started = time.perf_counter()
        result = self._kie.extract(ocr_result, request_id, self._catalog_mapper)
        fallback_reasons = self._should_fallback_to_llm(result, ocr_result)
        if fallback_reasons and ocr_result.reconstructed_text.strip():
            LOGGER.warning(
                "SER/RE triggering LLM fallback request_id=%s reasons=%s",
                request_id,
                fallback_reasons,
            )
            compact_output, _, llm_ms = self._student.generate(ocr_result.reconstructed_text)
            compact_output = _StudentRuntime._normalize_target(compact_output)
            mapped_output, catalog_mapping, catalog_warnings = self._map_business_catalogs(
                compact_output
            )
            multi_source_output = build_multi_source_output(
                mapped_output,
                ocr_result.passport_results,
                self._catalog_mapper,
                format_dates_dmy=self.settings.cpu_date_prefer_dmy,
            )
            warnings_list = list(
                dict.fromkeys(
                    [
                        *ocr_result.warnings,
                        *catalog_warnings,
                        f"LLM_FALLBACK_USED: {', '.join(fallback_reasons)}",
                    ]
                )
            )
            grounded = grounded_from_multi_value(
                multi_source_output,
                engine="ser_re_llm_fallback",
                fallback_used=True,
                warnings=warnings_list,
            )
            debug_copy = dict(result.debug)
            debug_copy["fallback_used"] = True
            debug_copy["fallback_reasons"] = fallback_reasons
            debug_copy["llm_fallback_ms"] = round(llm_ms, 1)
            return ProductionExtractionResponse(
                request_id=request_id,
                filename=filename,
                sha256=sha256,
                page_count=ocr_result.page_count,
                engine="ser_re_llm_fallback",
                extraction=multi_source_output,
                multi_source_output=multi_source_output,
                grounded_output=grounded,
                compact_model_output=compact_output,
                catalog_mapped_output=mapped_output,
                catalog_mapping=catalog_mapping,
                passport_results=ocr_result.passport_results,
                pages=ocr_result.pages,
                engine_debug=debug_copy,
                reconstructed_text=(
                    ocr_result.reconstructed_text
                    if self.settings.production_include_reconstructed_text
                    else None
                ),
                warnings=warnings_list,
                timings=ProductionTiming(
                    render_ms=ocr_result.timings.render_ms,
                    orientation_ms=ocr_result.timings.orientation_ms,
                    classification_ms=ocr_result.timings.classification_ms,
                    ocr_ms=ocr_result.timings.ocr_ms,
                    reconstruction_ms=ocr_result.timings.reconstruction_ms,
                    passport_mrz_ms=ocr_result.timings.passport_mrz_ms,
                    passport_mrz_status=ocr_result.timings.passport_mrz_status,
                    extraction_ms=(time.perf_counter() - started) * 1000,
                    total_ms=(time.perf_counter() - total_started) * 1000,
                    **result.timings,
                ),
            )

        json_started = time.perf_counter()
        output = build_multi_source_output(
            {},
            ocr_result.passport_results,
            self._catalog_mapper,
            base_output=result.output,
            visa_form_results=ocr_result.visa_form_results,
            allow_name_birth_matching=False,
            format_dates_dmy=self.settings.cpu_date_prefer_dmy,
        )
        json_ms = (time.perf_counter() - json_started) * 1000
        warnings_list = list(dict.fromkeys([*ocr_result.warnings, *result.warnings]))
        grounded = getattr(result, "grounded", None)
        if grounded is not None:
            from app.services.kie_output import merge_passport_into_grounded

            grounded = merge_passport_into_grounded(
                grounded,
                ocr_result.passport_results,
                self._catalog_mapper,
                visa_form_results=ocr_result.visa_form_results,
                format_dates_dmy=self.settings.cpu_date_prefer_dmy,
                pad_x=self.settings.cpu_grounded_bbox_pad_x,
                pad_y=self.settings.cpu_grounded_bbox_pad_y,
            )
            grounded.warnings = warnings_list
        response = ProductionExtractionResponse(
            request_id=request_id,
            filename=filename,
            sha256=sha256,
            page_count=ocr_result.page_count,
            engine=self.settings.cpu_extraction_engine,
            extraction=output,
            multi_source_output=output,
            grounded_output=grounded,
            compact_model_output={
                "engine": self.settings.cpu_extraction_engine,
                "entity_count": len(result.debug.get("entities", [])),
                "person_candidate_count": len(result.output.applicants),
            },
            catalog_mapped_output=result.output.model_dump(mode="json"),
            catalog_mapping=result.catalog_report,
            passport_results=ocr_result.passport_results,
            visa_form_results=ocr_result.visa_form_results,
            pages=ocr_result.pages,
            engine_debug=result.debug,
            reconstructed_text=(
                ocr_result.reconstructed_text
                if self.settings.production_include_reconstructed_text
                else None
            ),
            warnings=warnings_list,
            timings=ProductionTiming(
                render_ms=ocr_result.timings.render_ms,
                orientation_ms=ocr_result.timings.orientation_ms,
                classification_ms=ocr_result.timings.classification_ms,
                ocr_ms=ocr_result.timings.ocr_ms,
                reconstruction_ms=ocr_result.timings.reconstruction_ms,
                passport_mrz_ms=ocr_result.timings.passport_mrz_ms,
                passport_mrz_status=ocr_result.timings.passport_mrz_status,
                extraction_ms=(time.perf_counter() - started) * 1000,
                total_ms=(time.perf_counter() - total_started) * 1000,
                **result.timings,
                json_build_ms=json_ms,
            ),
        )
        LOGGER.info(
            "Extraction KIE completed request_id=%s filename=%r persons=%d ser_ms=%.1f role_ms=%.1f re_ms=%.1f total_ms=%.1f",
            request_id,
            filename,
            len(output.applicants),
            response.timings.ser_ms,
            response.timings.role_ms,
            response.timings.re_ms,
            response.timings.total_ms,
        )
        return response

    def initialize(self) -> None:
        if not self.settings.production_extraction_enabled or self._ready:
            return
        self._loading = True
        try:
            if self.settings.cpu_extraction_engine == "ser_pointer":
                from app.services.cpu_pointer_kie import CpuPointerKieRuntime
                self._kie = CpuPointerKieRuntime(self.settings)
                self._http_client = httpx.Client(timeout=self.settings.production_ocr_service_timeout_seconds)
                self._models = [
                    ProductionModelStatus(
                        name="ser_pointer",
                        loaded=True,
                        device="cpu",
                        model=str(self._kie.model_dir),
                        message="Single-pass Joint LayoutLMv3 SER + Role + 2D Biaffine Pointer.",
                    )
                ]
                if self.settings.cpu_kie_llm_fallback_enabled:
                    if self.settings.cpu_llama_server_url:
                        self._student = LlamaServerStudentRuntime(self.settings)
                    else:
                        self._student = _StudentRuntime(self.settings)
                    self._models.append(
                        ProductionModelStatus(
                            name="llm_fallback",
                            loaded=True,
                            device=self._student.device,
                            model=str(self._student.model_dir),
                            message="Hybrid LLM fallback enabled via CPU_KIE_LLM_FALLBACK_ENABLED.",
                        )
                    )
                if self.settings.production_warmup_models:
                    self._kie.warmup()
                self._ready = True
                self._error = None
                LOGGER.info(
                    "CPU extraction engine ready engine=ser_pointer model=%s threads=%d",
                    self._kie.model_dir,
                    self._kie.threads,
                )
                return
            if self.settings.cpu_extraction_engine == "ser_re":
                from app.services.cpu_kie import CpuKieRuntime
                self._kie = CpuKieRuntime(self.settings)
                self._http_client = httpx.Client(timeout=self.settings.production_ocr_service_timeout_seconds)
                self._models = [ProductionModelStatus(name=name, loaded=True, device="cpu", model=str(path),
                    message="Experimental SER/RE checkpoint; provisional associations.") for name,path in
                    [("ser", self._kie.model_dir), ("re", self._kie.re_dir)]]
                if self.settings.cpu_kie_llm_fallback_enabled:
                    if self.settings.cpu_llama_server_url:
                        self._student = LlamaServerStudentRuntime(self.settings)
                    else:
                        self._student = _StudentRuntime(self.settings)
                    self._models.append(
                        ProductionModelStatus(
                            name="llm_fallback",
                            loaded=True,
                            device=self._student.device,
                            model=str(self._student.model_dir),
                            message="Hybrid LLM fallback enabled via CPU_KIE_LLM_FALLBACK_ENABLED.",
                        )
                    )
                if self.settings.production_warmup_models:
                    self._kie.warmup()
                self._ready = True
                self._error = None
                LOGGER.info(
                    "CPU extraction engine ready engine=ser_re ser_engine=%s llm_fallback=%s",
                    getattr(self._kie, "ser_engine", "pytorch"),
                    self.settings.cpu_kie_llm_fallback_enabled,
                )
                return
            if self.settings.cpu_llama_server_url:
                self._student = LlamaServerStudentRuntime(self.settings)
                student_msg = f"Local CPU llama-server ({self.settings.cpu_llama_server_url}); no GPU runtime."
            else:
                self._student = _StudentRuntime(self.settings)
                student_msg = "Local Transformers CPU; no vLLM or GPU runtime."
            self._http_client = httpx.Client(
                timeout=self.settings.production_ocr_service_timeout_seconds
            )
            self._models = [ProductionModelStatus(
                name="student_extractor", loaded=True, device=self._student.device,
                model=str(self._student.model_dir),
                message=student_msg,
            )]
            if self.settings.production_warmup_models:
                self._student.warmup()
            self._ready = True
            self._error = None
            LOGGER.info("CPU student runtime ready device=%s model=%s", self._student.device, self._student.model_dir)
        except Exception as exc:
            self._error = str(exc)
            raise
        finally:
            self._loading = False

    def _acquire_worker_lock(self) -> bool:
        timeout = getattr(self.settings, "cpu_queue_wait_timeout_seconds", 0.0)
        if timeout and timeout > 0:
            return self._lock.acquire(timeout=timeout)
        return self._lock.acquire(blocking=False)

    def extract(self, *, pdf_path: Path, filename: str, sha256: str):
        if not self._ready:
            raise ProductionExtractionError(self._error or "CPU models are not ready.")
        if not self._acquire_worker_lock():
            raise ProductionExtractionError("The CPU extraction worker is busy. Retry shortly.")
        try:
            return self._extract_split_locked(pdf_path=pdf_path, filename=filename, sha256=sha256)
        finally:
            self._lock.release()

    def extract_field_from_image(
        self, *, image_bytes: bytes, field: str | None = None
    ):
        """OCR a single cropped/full image and optionally normalize/map it by field catalog."""
        import re
        from app.schemas.production_extraction import (
            FieldExtractResponse,
            InternalImageOcrResponse,
        )
        from app.services.kie_output import (
            CODE_FIELDS,
            DATE_FIELDS,
            date_candidates,
            normalize_full_name,
        )

        if not self._ready:
            raise ProductionExtractionError(self._error or "CPU models are not ready.")
        if self._http_client is None:
            raise ProductionExtractionError("OCR HTTP client has not been initialized.")

        started = time.perf_counter()
        try:
            response = self._http_client.post(
                f"{self.settings.production_ocr_service_base_url}/image-text",
                files={"file": ("crop.png", image_bytes, "application/octet-stream")},
            )
        except httpx.HTTPError as exc:
            raise ProductionExtractionError(f"OCR service request failed: {exc}") from exc
        if response.status_code == 429:
            raise ProductionExtractionError(
                "The OCR CPU worker is busy. Retry this request shortly."
            )
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except (TypeError, ValueError):
                detail = response.text
            raise ProductionExtractionError(
                f"OCR service returned HTTP {response.status_code}: "
                f"{detail or 'unknown error'}"
            )
        from app.services.multi_source_aggregation import _repair_ctc_stuttered_date

        ocr_res = InternalImageOcrResponse.model_validate(response.json())
        raw_text = " ".join((ocr_res.raw_text or "").split()).strip()
        field_key = (field or "").strip().lower() or None
        if field_key and "." in field_key:
            field_key = field_key.split(".", 1)[1].strip() or None

        # Map common FE/API aliases to internal normalizer keys while preserving caller's field_key in response
        alias_map = {
            "passport_no": "passport_number",
            "pp": "passport_number",
            "nm": "full_name",
            "sex": "gender",
            "nat": "nationality",
            "pt": "passport_type",
            "vt": "visa_type",
            "ne": "number_of_entries",
            "dob": "date_of_birth",
            "in": "entry_date",
            "out": "exit_date",
            "pid": "passport_issue_date",
            "pex": "passport_expiration",
        }
        norm_field = alias_map.get(field_key, field_key) if field_key else None

        value: str | None = raw_text or None
        mapping_status = "NOT_APPLICABLE"
        candidates: list[str] = []

        if norm_field and raw_text:
            if norm_field in CODE_FIELDS and self._catalog_mapper is not None:
                decision = self._catalog_mapper.map_decision(norm_field, raw_text, 1)
                if decision.status == "UNMAPPED":
                    value = raw_text
                    mapping_status = "UNMAPPED"
                elif decision.status == "AMBIGUOUS":
                    candidates = [item["code"] for item in decision.candidates if item.get("code")]
                    value = candidates[0] if candidates else raw_text
                    mapping_status = "AMBIGUOUS"
                elif decision.canonical_value:
                    value = decision.canonical_value
                    mapping_status = "MAPPED"
                else:
                    value = raw_text
                    mapping_status = "UNMAPPED"
            elif norm_field in DATE_FIELDS:
                cands = date_candidates(raw_text, prefer_dmy=self.settings.cpu_date_prefer_dmy)
                if not cands:
                    repaired = _repair_ctc_stuttered_date(raw_text)
                    if repaired:
                        cands = date_candidates(repaired, prefer_dmy=self.settings.cpu_date_prefer_dmy)
                if cands:
                    value = cands[0]
                    candidates = cands[1:]
                    mapping_status = "NORMALIZED"
                else:
                    value = raw_text
                    mapping_status = "UNMAPPED"
            elif norm_field == "full_name":
                value = normalize_full_name(raw_text) or raw_text
                mapping_status = "NORMALIZED"
            elif norm_field == "passport_number":
                cleaned_pp = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
                value = cleaned_pp or raw_text
                mapping_status = "NORMALIZED"

        return FieldExtractResponse(
            field=field_key,
            raw_text=raw_text,
            value=value,
            mapping_status=mapping_status,
            confidence=ocr_res.confidence,
            candidates=candidates,
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
        )
