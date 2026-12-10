from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.teacher_extraction import CompactDocumentExtraction
from app.schemas.visa_form_reading import VisaFormPageReading


class ProductionModelStatus(BaseModel):
    name: str
    loaded: bool
    device: str | None = None
    model: str | None = None
    message: str | None = None


class ProductionReadinessResponse(BaseModel):
    enabled: bool
    ready: bool
    loading: bool
    seal_detection_enabled: bool = False
    models: list[ProductionModelStatus] = Field(default_factory=list)
    error: str | None = None


class ProductionPageResult(BaseModel):
    page_number: int = Field(ge=1)
    rotation_angle: int
    orientation_confidence: float = Field(ge=0.0, le=1.0)
    page_type: str
    classification_confidence: float = Field(ge=0.0, le=1.0)
    used_for_extraction: bool
    ocr_token_count: int = Field(ge=0)
    ocr_processing_time_ms: float = Field(ge=0.0)


class ProductionTiming(BaseModel):
    render_ms: float = Field(ge=0.0)
    orientation_ms: float = Field(ge=0.0)
    classification_ms: float = Field(ge=0.0)
    ocr_ms: float = Field(ge=0.0)
    reconstruction_ms: float = Field(ge=0.0)
    passport_mrz_ms: float = Field(default=0.0, ge=0.0)
    passport_mrz_status: str = "NOT_REQUESTED"
    extraction_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)
    ser_ms: float = Field(default=0., ge=0.)
    role_ms: float = Field(default=0., ge=0.)
    person_candidates_ms: float = Field(default=0., ge=0.)
    re_ms: float = Field(default=0., ge=0.)
    identity_re_ms: float = Field(default=0., ge=0.)
    mapping_ms: float = Field(default=0., ge=0.)
    json_build_ms: float = Field(default=0., ge=0.)


class ProductionOcrTiming(BaseModel):
    render_ms: float = Field(ge=0.0)
    orientation_ms: float = Field(ge=0.0)
    classification_ms: float = Field(ge=0.0)
    ocr_ms: float = Field(ge=0.0)
    reconstruction_ms: float = Field(ge=0.0)
    passport_mrz_ms: float = Field(default=0.0, ge=0.0)
    passport_mrz_status: str = "NOT_REQUESTED"
    total_ms: float = Field(ge=0.0)


class PassportMrzCheck(BaseModel):
    name: str
    expected: str
    actual: str | None = None
    passed: bool


class PassportMrzPageInput(BaseModel):
    page_number: int = Field(ge=1)
    image_base64: str = Field(min_length=1)


class PassportMrzBatchRequest(BaseModel):
    request_id: str
    pages: list[PassportMrzPageInput]


class PassportMrzPageResult(BaseModel):
    page_number: int = Field(ge=1)
    found: bool
    document_type: str | None = None
    checksum_pass: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    detector_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    average_ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    lines: list[str] = Field(default_factory=list)
    fields: dict[str, str | None] = Field(default_factory=dict)
    checks: list[PassportMrzCheck] = Field(default_factory=list)
    mrz_bbox: list[int] | None = None
    page_width: int | None = None
    page_height: int | None = None
    processing: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class PassportMrzBatchResponse(BaseModel):
    request_id: str
    pages: list[PassportMrzPageResult]
    total_ms: float = Field(ge=0.0)


class PassportMrzReadinessResponse(BaseModel):
    enabled: bool
    ready: bool
    loading: bool
    detector_model: str | None = None
    recognizer_model: str | None = None
    detector_device: str | None = None
    recognizer_device: str | None = None
    error: str | None = None


class KieOcrToken(BaseModel):
    id: str
    order: int
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float = Field(ge=0., le=1.)


class KieOcrPage(BaseModel):
    page_number: int = Field(ge=1)
    page_type: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image_base64: str
    image_sha256: str
    tokens: list[KieOcrToken]
    original_width: int | None = Field(default=None, gt=0)
    original_height: int | None = Field(default=None, gt=0)
    rotation_angle: int = 0
    crop_box: tuple[int, int, int, int] | None = None
    scale: float = Field(default=1.0, gt=0.0)


class ProductionOcrResponse(BaseModel):
    filename: str
    sha256: str
    page_count: int = Field(ge=1)
    reconstructed_text: str
    passport_results: list[PassportMrzPageResult] = Field(default_factory=list)
    visa_form_results: list[VisaFormPageReading] = Field(default_factory=list)
    pages: list[ProductionPageResult]
    timings: ProductionOcrTiming
    warnings: list[str] = Field(default_factory=list)
    kie_pages: list[KieOcrPage] = Field(default_factory=list)


class ProductionPageClassScore(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class ProductionPageClassificationPreview(BaseModel):
    page_number: int = Field(ge=1)
    image_content_type: str = "image/png"
    image_base64: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    rotation_angle: int
    orientation_confidence: float = Field(ge=0.0, le=1.0)
    predicted_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_predictions: list[ProductionPageClassScore]
    is_extraction_target: bool


class ProductionPageClassificationTiming(BaseModel):
    render_ms: float = Field(ge=0.0)
    orientation_ms: float = Field(ge=0.0)
    classification_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)


class ProductionPageClassificationResponse(BaseModel):
    filename: str
    sha256: str
    page_count: int = Field(ge=1)
    target_page_types: list[str]
    pages: list[ProductionPageClassificationPreview]
    timings: ProductionPageClassificationTiming


class ProductionCatalogMappingEntry(BaseModel):
    field: str
    applicant_index: int | None = None
    raw_value: str | None = None
    canonical_value: str | None = None
    status: str
    matched_alias: str | None = None
    match_score: float | None = Field(default=None, ge=0.0, le=100.0)
    second_best_score: float | None = Field(default=None, ge=0.0, le=100.0)
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class ProductionCatalogMappingReport(BaseModel):
    catalog_version: str
    entries: list[ProductionCatalogMappingEntry] = Field(default_factory=list)
    unmapped_count: int = Field(default=0, ge=0)


def _null_value_list() -> list[str | None]:
    return [None]


class MultiValueBusinessNote(BaseModel):
    note_number: list[str | None] = Field(default_factory=_null_value_list)
    sender_organization: list[str | None] = Field(default_factory=_null_value_list)
    request_type_code: list[str | None] = Field(default_factory=_null_value_list)
    issue_date: list[str | None] = Field(default_factory=_null_value_list)
    issue_place: list[str | None] = Field(default_factory=_null_value_list)
    recipient_organization: list[str | None] = Field(default_factory=_null_value_list)
    reference_number: list[str | None] = Field(default_factory=_null_value_list)


class MultiValueBusinessApplicant(BaseModel):
    full_name: list[str | None] = Field(default_factory=_null_value_list)
    date_of_birth: list[str | None] = Field(default_factory=_null_value_list)
    gender: list[str | None] = Field(default_factory=_null_value_list)
    nationality: list[str | None] = Field(default_factory=_null_value_list)
    passport_number: list[str | None] = Field(default_factory=_null_value_list)
    passport_type: list[str | None] = Field(default_factory=_null_value_list)
    passport_issue_date: list[str | None] = Field(default_factory=_null_value_list)
    passport_expiration: list[str | None] = Field(default_factory=_null_value_list)
    passport_issuing_authority: list[str | None] = Field(default_factory=_null_value_list)
    visa_type: list[str | None] = Field(default_factory=_null_value_list)
    number_of_entries: list[str | None] = Field(default_factory=_null_value_list)
    entry_date: list[str | None] = Field(default_factory=_null_value_list)
    exit_date: list[str | None] = Field(default_factory=_null_value_list)
    proposed_place_of_visa_collection: list[str | None] = Field(default_factory=_null_value_list)
    port_of_entry: list[str | None] = Field(default_factory=_null_value_list)
    job_title: list[str | None] = Field(default_factory=_null_value_list)
    organization: list[str | None] = Field(default_factory=_null_value_list)
    occupation: list[str | None] = Field(default_factory=_null_value_list)


class DocumentPageClassificationSummary(BaseModel):
    page_number: int = Field(ge=1)
    page_type: str
    classification_confidence: float = Field(ge=0.0, le=1.0)
    used_for_extraction: bool
    passport_no: str | None = None


class MultiValueBusinessOutput(BaseModel):
    note: MultiValueBusinessNote
    applicants: list[MultiValueBusinessApplicant] = Field(default_factory=list)
    pages: list[DocumentPageClassificationSummary] = Field(default_factory=list)


class GroundedFieldValue(BaseModel):
    value: str
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_text: str | None = None
    page: int | None = None
    bbox: list[int] | None = None
    page_width: int | None = None
    page_height: int | None = None


class GroundedBusinessNote(BaseModel):
    note_number: list[GroundedFieldValue] = Field(default_factory=list)
    sender_organization: list[GroundedFieldValue] = Field(default_factory=list)
    request_type_code: list[GroundedFieldValue] = Field(default_factory=list)
    issue_date: list[GroundedFieldValue] = Field(default_factory=list)
    issue_place: list[GroundedFieldValue] = Field(default_factory=list)
    recipient_organization: list[GroundedFieldValue] = Field(default_factory=list)
    reference_number: list[GroundedFieldValue] = Field(default_factory=list)


class GroundedBusinessApplicant(BaseModel):
    full_name: list[GroundedFieldValue] = Field(default_factory=list)
    date_of_birth: list[GroundedFieldValue] = Field(default_factory=list)
    gender: list[GroundedFieldValue] = Field(default_factory=list)
    nationality: list[GroundedFieldValue] = Field(default_factory=list)
    passport_number: list[GroundedFieldValue] = Field(default_factory=list)
    passport_type: list[GroundedFieldValue] = Field(default_factory=list)
    passport_issue_date: list[GroundedFieldValue] = Field(default_factory=list)
    passport_expiration: list[GroundedFieldValue] = Field(default_factory=list)
    passport_issuing_authority: list[GroundedFieldValue] = Field(default_factory=list)
    visa_type: list[GroundedFieldValue] = Field(default_factory=list)
    number_of_entries: list[GroundedFieldValue] = Field(default_factory=list)
    entry_date: list[GroundedFieldValue] = Field(default_factory=list)
    exit_date: list[GroundedFieldValue] = Field(default_factory=list)
    proposed_place_of_visa_collection: list[GroundedFieldValue] = Field(default_factory=list)
    port_of_entry: list[GroundedFieldValue] = Field(default_factory=list)
    job_title: list[GroundedFieldValue] = Field(default_factory=list)
    organization: list[GroundedFieldValue] = Field(default_factory=list)
    occupation: list[GroundedFieldValue] = Field(default_factory=list)


class GroundedBusinessOutput(BaseModel):
    note: GroundedBusinessNote
    applicants: list[GroundedBusinessApplicant] = Field(default_factory=list)
    pages: list[DocumentPageClassificationSummary] = Field(default_factory=list)
    engine: str = "ser_re"
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)


class ScoredFieldValue(BaseModel):
    value: str | None
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)


def _empty_scored_values() -> list[ScoredFieldValue]:
    return [ScoredFieldValue(value=None)]


class ScoredBusinessNote(BaseModel):
    note_number: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    sender_organization: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    request_type_code: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    issue_date: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    issue_place: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    recipient_organization: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    reference_number: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)


class ScoredBusinessApplicant(BaseModel):
    full_name: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    date_of_birth: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    gender: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    nationality: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    passport_number: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    passport_type: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    passport_issue_date: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    passport_expiration: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    passport_issuing_authority: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    visa_type: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    number_of_entries: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    entry_date: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    exit_date: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    proposed_place_of_visa_collection: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    port_of_entry: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    job_title: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    organization: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)
    occupation: list[ScoredFieldValue] = Field(default_factory=_empty_scored_values)


class ScoredBusinessOutput(BaseModel):
    note: ScoredBusinessNote
    applicants: list[ScoredBusinessApplicant] = Field(default_factory=list)
    pages: list[DocumentPageClassificationSummary] = Field(default_factory=list)


class ProductionExtractionResponse(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    request_id: str
    filename: str
    sha256: str
    page_count: int = Field(ge=1)
    extraction: CompactDocumentExtraction | MultiValueBusinessOutput
    compact_model_output: dict[str, Any]
    catalog_mapped_output: dict[str, Any] | None = None
    catalog_mapping: ProductionCatalogMappingReport | None = None
    multi_source_output: MultiValueBusinessOutput | None = None
    grounded_output: GroundedBusinessOutput | None = None
    passport_results: list[PassportMrzPageResult] = Field(default_factory=list)
    visa_form_results: list[VisaFormPageReading] = Field(default_factory=list)
    reconstructed_text: str | None = None
    pages: list[ProductionPageResult]
    timings: ProductionTiming
    warnings: list[str] = Field(default_factory=list)
    engine: str = "llm"
    engine_debug: dict[str, Any] | None = None


class InternalImageOcrResponse(BaseModel):
    raw_text: str = ""
    confidence: float = 0.0
    token_count: int = 0
    elapsed_ms: float = 0.0


class FieldExtractResponse(BaseModel):
    field: str | None = None
    raw_text: str = ""
    value: str | None = None
    mapping_status: str = "NOT_APPLICABLE"
    confidence: float = 0.0
    candidates: list[str] = Field(default_factory=list)
    elapsed_ms: float = 0.0


