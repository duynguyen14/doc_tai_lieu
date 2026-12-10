from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from app.compat import StrEnum

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class DevicePreference(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"
    AUTO = "auto"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8",
        case_sensitive=False, extra="ignore",
    )
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    page_classifier_model_path: Path | None = Path("models/page_classifier/model.onnx")
    page_classifier_labels_path: Path | None = Path("models/page_classifier/labels.json")
    page_classifier_batch_size: int = Field(default=64, ge=1, le=1024)
    text_reconstruction_line_tolerance: float = Field(default=0.55, ge=0.1, le=1.5)
    ocr_runtime_gpu_device_id: int = Field(default=0, ge=0)
    ocr_detection_model_name: str = "PP-OCRv6_medium_det"
    ocr_recognition_model_name: str = "latin_PP-OCRv5_mobile_rec"
    ocr_detection_model_dir: Path | None = Path("models/ocr/detection")
    ocr_recognition_model_dir: Path | None = Path("models/ocr/recognition")
    ocr_enable_hpi: bool = False
    # Paddle 3.3.x can fail converting PIR array attributes in oneDNN CPU kernels.
    ocr_enable_mkldnn: bool = False
    ocr_recognition_batch_size: int = Field(default=16, ge=1, le=256)
    ocr_cpu_threads: int = Field(default=4, ge=1, le=128)
    ocr_min_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    ocr_orientation_model_name: str = "PP-LCNet_x1_0_doc_ori"
    ocr_orientation_model_dir: Path | None = Path("models/ocr/orientation")
    ocr_orientation_min_confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    ocr_enable_content_crop: bool = True
    ocr_content_thumbnail_max_side: int = Field(default=1400, ge=320, le=4000)
    ocr_content_padding_ratio: float = Field(default=0.05, ge=0.0, le=0.25)
    ocr_content_min_components: int = Field(default=8, ge=1, le=1000)
    ocr_content_min_area_ratio: float = Field(default=0.0002, ge=0.0, le=0.10)
    ocr_content_max_crop_area_ratio: float = Field(default=0.95, ge=0.10, le=1.0)
    ocr_upscale_target_text_height: int = Field(default=30, ge=12, le=96)
    ocr_upscale_max_factor: float = Field(default=2.5, ge=1.0, le=4.0)
    ocr_upscale_max_processed_side: int = Field(default=5000, ge=1000, le=12000)
    ocr_enable_selective_refinement: bool = True
    ocr_refinement_version: str = "selective-multiscale-v1"
    ocr_refinement_scales: str = "2.0,3.0"
    ocr_refinement_confidence_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    ocr_refinement_candidate_min_confidence: float = Field(
        default=0.70, ge=0.0, le=1.0
    )
    ocr_refinement_agreement_similarity: float = Field(default=0.96, ge=0.0, le=1.0)
    ocr_refinement_min_confidence_gain: float = Field(default=0.05, ge=0.0, le=1.0)
    ocr_refinement_max_regions: int = Field(default=32, ge=0, le=256)
    ocr_refinement_max_seconds: float = Field(default=15.0, ge=0.1, le=300.0)
    ocr_refinement_padding_ratio: float = Field(default=0.12, ge=0.0, le=0.75)
    ocr_refinement_max_crop_side: int = Field(default=2400, ge=320, le=8000)
    ocr_refinement_protect_digits: bool = True
    paddle_pdx_model_source: str = "BOS"
    paddle_pdx_disable_model_source_check: bool = True
    production_extraction_enabled: bool = False
    production_ocr_service_enabled: bool = False
    production_ocr_service_timeout_seconds: float = Field(
        default=300.0, ge=1.0, le=3600.0
    )
    production_warmup_models: bool = True
    production_api_key: str | None = None
    production_api_key_header: str = "X-API-Key"
    production_ocr_page_types: str = (
        "DIPLOMATIC_NOTE,APPLICANT_TABLE,APPLICANT_LIST"
    )
    production_ocr_enable_small_text_upscale: bool = False
    production_ocr_enable_refinement: bool = False
    production_catalog_mapping_enabled: bool = True
    production_catalog_path: Path = Path("config/business_catalog.v1.json")
    production_page_type_mapping_path: Path = Path("config/page_type_mapping.v1.json")
    production_passport_service_enabled: bool = True
    production_passport_service_url: str = "http://127.0.0.1:18007/internal/v1/passports"
    production_passport_service_timeout_seconds: float = Field(
        default=60.0, ge=0.1, le=60.0
    )
    production_passport_page_types: str = "PASSPORT_FRONT"
    production_visa_form_enabled: bool = False
    visa_form_model_path: Path = Path("models/visa_form/detector.onnx")
    visa_form_image_size: int = Field(default=1280, ge=320, le=1920)
    visa_form_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    visa_form_crop_padding: int = Field(default=8, ge=0, le=100)
    visa_form_cpu_threads: int = Field(default=4, ge=1, le=128)
    passport_mrz_service_enabled: bool = False
    passport_mrz_detector_model_path: Path = Path(
        "models/passport_mrz/detector.onnx"
    )
    passport_mrz_detector_image_size: int = Field(default=640, ge=320, le=1920)
    passport_mrz_detector_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    passport_mrz_detector_rotation_fallback: bool = True
    passport_mrz_detector_rotation_min_confidence: float = Field(
        default=0.85, ge=0.0, le=1.0
    )
    passport_mrz_detector_max_workers: int = Field(default=4, ge=1, le=32)
    passport_mrz_ocr_model_dir: Path = Path("models/passport_mrz/recognition")
    passport_mrz_ocr_dict_path: Path = Path(
        "models/passport_mrz/recognition/mrz_dict.txt"
    )
    passport_mrz_ocr_gpu_device_id: int = Field(default=0, ge=0)
    passport_mrz_ocr_gpu_memory_mb: int = Field(default=500, ge=64, le=16384)
    passport_mrz_ocr_cpu_threads: int = Field(default=4, ge=1, le=128)
    passport_mrz_ocr_workers: int = Field(default=2, ge=1, le=16)
    passport_mrz_ocr_batch_size: int = Field(default=16, ge=1, le=256)
    passport_mrz_ocr_min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    passport_mrz_preload_models: bool = True
    passport_mrz_warmup_models: bool = True
    passport_mrz_max_batch_pages: int = Field(default=32, ge=1, le=256)
    pdf_dpi: int = Field(default=250, ge=72, le=400)
    max_file_size_mb: int = Field(default=30, ge=1, le=500)
    max_pages: int = Field(default=50, ge=1, le=1000)
    max_render_pixels: int = Field(default=25_000_000, ge=1_000_000)
    low_confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)

    production_require_gpu: Literal[False] = False
    production_split_runtime: Literal[True] = True
    production_student_api_base_url: None = None
    production_student_precision: Literal["fp32"] = "fp32"
    production_ocr_classifier_device: Literal[DevicePreference.CPU] = DevicePreference.CPU
    ocr_runtime_device: Literal[DevicePreference.CPU] = DevicePreference.CPU
    ocr_runtime_allow_cpu_fallback: Literal[True] = True
    passport_mrz_detector_device: Literal[DevicePreference.CPU] = DevicePreference.CPU
    passport_mrz_ocr_device: Literal[DevicePreference.CPU] = DevicePreference.CPU
    cpu_student_threads: int = Field(default=4, ge=1, le=128)
    cpu_student_interop_threads: int = Field(default=1, ge=1, le=16)
    cpu_extraction_engine: Literal["llm", "ser_re", "ser_pointer"] = "llm"
    cpu_pointer_model_dir: Path = Path("models/kie_pointer_v1")
    cpu_pointer_engine: Literal["pytorch", "openvino"] = "openvino"
    cpu_pointer_openvino_xml: Path | None = None
    cpu_pointer_threads: int | None = Field(default=None, ge=1, le=128)
    cpu_pointer_role_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    cpu_ser_model_dir: Path = Path("models/kie/ser")
    cpu_ser_engine: Literal["pytorch", "openvino"] = "pytorch"
    cpu_ser_openvino_xml: Path | None = None
    cpu_re_model_dir: Path = Path("models/kie/re")
    cpu_role_model_dir: Path | None = None
    cpu_role_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    cpu_kie_threads: int = Field(default=4, ge=1, le=128)
    cpu_ser_threads: int | None = Field(default=None, ge=1, le=128)
    cpu_re_threads: int | None = Field(default=None, ge=1, le=128)
    cpu_role_threads: int | None = Field(default=None, ge=1, le=128)
    cpu_kie_interop_threads: int = Field(default=1, ge=1, le=16)
    cpu_kie_cpu_cores: str | None = None
    cpu_kie_re_batch_size: int = Field(default=8, ge=1, le=64)
    cpu_kie_entity_min_confidence: float = Field(default=0.5, ge=0., le=1.)
    cpu_kie_max_person_candidates: int = Field(default=64, ge=1, le=256)
    cpu_kie_max_relation_candidates: int = Field(default=20000, ge=1, le=100000)
    cpu_date_prefer_dmy: bool = True
    cpu_grounded_bbox_pad_x: int = Field(default=10, ge=0, le=200)
    cpu_grounded_bbox_pad_y: int = Field(default=8, ge=0, le=200)
    cpu_kie_llm_fallback_enabled: bool = False
    cpu_kie_llm_fallback_on_unresolved: bool = True
    cpu_kie_llm_fallback_on_no_applicant: bool = True
    cpu_kie_llm_fallback_on_mrz_mismatch: bool = True
    cpu_ocr_engine: Literal["paddle", "onnxruntime", "openvino"] = "paddle"
    cpu_ocr_detector_threads: int = Field(default=16, ge=1, le=128)
    cpu_ocr_recognizer_threads: int = Field(default=4, ge=1, le=128)
    cpu_ocr_limit_side_len: int = Field(default=1280, ge=320, le=8192)
    cpu_ocr_page_workers: int = Field(default=1, ge=1, le=8)
    cpu_ocr_numa_node: int | None = None
    cpu_ocr_cpu_cores: str | None = None
    cpu_orientation_onnx_model_path: Path | None = None
    cpu_orientation_threads: int = Field(default=8, ge=1, le=128)
    cpu_two_pass_render_enabled: bool = False
    cpu_two_pass_low_dpi: int = Field(default=100, ge=72, le=200)
    cpu_two_pass_min_pages: int = Field(default=1, ge=1, le=100)
    cpu_pdf_render_workers: int = Field(default=4, ge=1, le=32)
    cpu_readiness_cache_seconds: float = Field(default=3.0, ge=0.0, le=60.0)
    cpu_kie_image_max_side: int = Field(default=512, ge=0, le=4096)
    cpu_llama_server_url: str | None = None
    cpu_llama_cache_prompt: bool = True
    cpu_llama_timeout_seconds: float = Field(default=300.0, ge=1.0, le=3600.0)
    cpu_llama_port: int = Field(default=18005, ge=1, le=65535)
    cpu_llama_server_bin: Path | None = None
    cpu_llama_gguf_path: Path | None = None
    cpu_llama_threads: int = Field(default=8, ge=1, le=128)
    cpu_llama_batch_threads: int = Field(default=20, ge=1, le=128)
    cpu_llama_context: int = Field(default=4096, ge=512, le=32768)
    cpu_llama_kv_type: Literal["f32", "f16", "q8_0"] = "f16"
    cpu_llama_flash_attn: Literal["off", "on", "auto"] = "on"
    cpu_llama_numa_node: int | None = None
    cpu_llama_cpu_cores: str | None = None
    cpu_llama_draft_gguf_path: Path | None = None
    cpu_llama_draft_n_max: int = Field(default=8, ge=1, le=64)
    cpu_llama_draft_n_min: int = Field(default=1, ge=0, le=32)
    cpu_llama_draft_p_min: float = Field(default=0.5, ge=0.0, le=1.0)
    cpu_llama_draft_threads: int | None = Field(default=None, ge=1, le=128)
    cpu_llama_draft_batch_threads: int | None = Field(default=None, ge=1, le=128)
    cpu_llama_cache_ram_mib: int = Field(default=512, ge=0, le=32768)
    cpu_api_host: str = "0.0.0.0"
    cpu_api_port: int = Field(default=18002, ge=1, le=65535)
    cpu_ocr_port: int = Field(default=18001, ge=1, le=65535)
    cpu_mrz_port: int = Field(default=18007, ge=1, le=65535)
    cpu_api_workers: int = Field(default=1, ge=1, le=8)
    cpu_ocr_workers: int = Field(default=1, ge=1, le=8)
    cpu_queue_wait_timeout_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)
    cpu_startup_timeout_seconds: int = Field(default=600, ge=1, le=3600)

    @model_validator(mode="after")
    def validate_private_urls(self):
        from urllib.parse import urlsplit
        urls = [self.production_ocr_service_url, self.production_passport_service_url]
        if self.cpu_llama_server_url:
            parsed = urlsplit(self.cpu_llama_server_url)
            if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError("CPU llama-server must use a loopback URL.")
            if parsed.port == 8005:
                raise ValueError("CPU llama-server must not point to GPU vLLM port 8005.")
        for value in urls:
            if urlsplit(value).hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError("CPU services must use loopback URLs, not the GPU production stack.")
        return self

    @model_validator(mode="after")
    def cpu_defaults(self):
        self.production_extraction_enabled = True
        self.production_ocr_service_enabled = True
        self.passport_mrz_service_enabled = True
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def ocr_refinement_scale_list(self) -> list[float]:
        values: list[float] = []
        for raw_value in self.ocr_refinement_scales.split(","):
            raw_value = raw_value.strip()
            if not raw_value:
                continue
            value = float(raw_value)
            if value < 1.0 or value > 6.0:
                raise ValueError("OCR_REFINEMENT_SCALES values must be between 1 and 6.")
            if value not in values:
                values.append(value)
        if self.ocr_enable_selective_refinement and len(values) < 2:
            raise ValueError(
                "OCR_REFINEMENT_SCALES must contain at least two distinct scales."
            )
        return values

    @property
    def production_ocr_page_type_list(self) -> list[str]:
        return [
            item.strip().upper()
            for item in self.production_ocr_page_types.split(",")
            if item.strip()
        ]

    @property
    def production_passport_service_base_url(self) -> str:
        base_url = self.production_passport_service_url.strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(
                "PRODUCTION_PASSPORT_SERVICE_URL must start with http:// or https://"
            )
        return base_url

    @property
    def production_passport_page_type_list(self) -> list[str]:
        return [
            item.strip().upper()
            for item in self.production_passport_page_types.split(",")
            if item.strip()
        ]

    @property
    def passport_mrz_detector_model_resolved_path(self) -> Path:
        return self.resolve_project_path(self.passport_mrz_detector_model_path)

    @property
    def passport_mrz_ocr_model_resolved_path(self) -> Path:
        return self.resolve_project_path(self.passport_mrz_ocr_model_dir)

    @property
    def passport_mrz_ocr_dict_resolved_path(self) -> Path:
        return self.resolve_project_path(self.passport_mrz_ocr_dict_path)

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def page_classifier_model_resolved_path(self) -> Path | None:
        return self.resolve_optional_project_path(self.page_classifier_model_path)

    @property
    def page_classifier_labels_resolved_path(self) -> Path | None:
        return self.resolve_optional_project_path(self.page_classifier_labels_path)

    @staticmethod
    def resolve_optional_project_path(path: Path | None) -> Path | None:
        if path is None:
            return None
        if path.is_absolute():
            return path.resolve()
        return (PROJECT_ROOT / path).resolve()

    @staticmethod
    def resolve_project_path(path: Path) -> Path:
        if path.is_absolute():
            return path.resolve()
        return (PROJECT_ROOT / path).resolve()


    production_ocr_service_url: str = "http://127.0.0.1:18001/internal/v1/ocr"

    production_student_model_dir: Path = Path(
        "models/student/merged_model"
    )

    production_student_max_input_tokens: int = Field(default=4096, ge=256, le=32768)

    production_student_max_new_tokens: int = Field(default=2048, ge=32, le=8192)

    production_include_reconstructed_text: bool = False

    @property
    def production_student_model_path(self) -> Path:
        return self.resolve_project_path(self.production_student_model_dir)

    @property
    def production_ocr_service_base_url(self) -> str:
        base_url = self.production_ocr_service_url.strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("PRODUCTION_OCR_SERVICE_URL must start with http:// or https://")
        return base_url

@lru_cache
def get_settings() -> Settings:
    return Settings()
