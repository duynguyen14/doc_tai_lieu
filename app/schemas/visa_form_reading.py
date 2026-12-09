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
