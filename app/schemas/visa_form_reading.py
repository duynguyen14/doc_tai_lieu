from __future__ import annotations

from pydantic import BaseModel, Field


VISA_FORM_FIELD_CODES: tuple[str, ...] = (
    "full_name",
    "date_of_birth",
    "place_of_birth",
    "gender",
    "nationality",
    "contact_address",
    "contact_phone",
    "contact_email",
    "sponsor_name",
    "sponsor_phone",
    "passport_number",
    "passport_expiration",
    "number_of_entries",
    "entry_date",
    "exit_date",
    "submission_place",
    "collection_place",
    "purpose_of_entry",
    "application_date",
)


class VisaFormToken(BaseModel):
    text: str
    confidence: float
    bbox: list[int]


class VisaFormFieldReading(BaseModel):
    field_code: str
    bbox: list[int]
    crop_bbox: list[int]
    detector_confidence: float
    raw_text: str = ""
    tokens: list[VisaFormToken] = Field(default_factory=list)
    values: list[str | None] = Field(default_factory=lambda: [None])
    mapping_status: str | None = None


class VisaFormPageReading(BaseModel):
    page_number: int
    page_width: int | None = None
    page_height: int | None = None
    fields: list[VisaFormFieldReading] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class InternalVisaFormPageResult(BaseModel):
    page_number: int
    page_type: str = "KHAC"
    classification_confidence: float = 0.0
    rotation_angle: int = 0
    is_visa_form: bool = False
    page_width: int = 0
    page_height: int = 0
    reading: VisaFormPageReading | None = None


class InternalVisaFormResponse(BaseModel):
    filename: str
    page_count: int
    visa_form_page_count: int = 0
    elapsed_ms: float = 0.0
    pages: list[InternalVisaFormPageResult] = Field(default_factory=list)


class VisaFormFieldValue(BaseModel):
    value: str | None = None
    raw_text: str = ""
    confidence: float = 0.0
    detector_confidence: float = 0.0
    bbox: list[int] = Field(default_factory=list)


class VisaFormCompactPage(BaseModel):
    page_number: int
    page_type: str = "VISA_APPLICATION_FORM"
    classification_confidence: float = 0.0
    rotation_angle: int = 0
    is_visa_form: bool = True
    page_width: int
    page_height: int
    fields: dict[str, VisaFormFieldValue] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)


class VisaFormExtractionResponse(BaseModel):
    filename: str
    page_count: int
    visa_form_page_count: int = 0
    elapsed_ms: float
    pages: list[VisaFormCompactPage] = Field(default_factory=list)
