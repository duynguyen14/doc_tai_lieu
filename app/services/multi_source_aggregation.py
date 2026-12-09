from __future__ import annotations

import re
from typing import Any

from app.schemas.production_extraction import (
    MultiValueBusinessApplicant,
    MultiValueBusinessNote,
    MultiValueBusinessOutput,
    PassportMrzPageResult,
)
from app.services.business_catalog import (
    BusinessCatalogMapper,
    normalize_catalog_alias,
)

APPLICANT_FIELDS = {
    "nm": "full_name",
    "dob": "date_of_birth",
    "sex": "gender",
    "nat": "nationality",
    "pp": "passport_number",
    "pt": "passport_type",
    "pid": "passport_issue_date",
    "pex": "passport_expiration",
    "vt": "visa_type",
    "ne": "number_of_entries",
    "in": "entry_date",
    "out": "exit_date",
}


def _value_list(value: Any) -> list[str | None]:
    if value is None or not str(value).strip():
        return [None]
    return [str(value).strip()]


def _add_value(values: list[str | None], value: str | None, *, field_name: str = "") -> None:
    from app.services.kie_output import distinct_value_key

    if value is None or not str(value).strip():
        if not values:
            values.append(None)
        return
    cleaned = str(value).strip()
    new_key = distinct_value_key(field_name, cleaned)
    if not any(
        item is not None and distinct_value_key(field_name, item) == new_key
        for item in values
    ):
        values[:] = [item for item in values if item is not None]
        values.append(cleaned)


def _passport_key(value: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())


def _identity_key(name: str | None, birth_date: str | None) -> tuple[str, str]:
    return normalize_catalog_alias(name or ""), (birth_date or "").strip()


def _full_name(fields: dict[str, str | None]) -> str | None:
    from app.services.kie_output import normalize_full_name

    parts = [fields.get("surname"), fields.get("given_names")]
    value = " ".join(part.strip() for part in parts if part and part.strip())
    return normalize_full_name(value)


def _blank_applicant() -> MultiValueBusinessApplicant:
    return MultiValueBusinessApplicant()


def _from_student(applicant: dict[str, Any]) -> MultiValueBusinessApplicant:
    from app.services.kie_output import normalize_full_name

    payload = {}
    for alias, field_name in APPLICANT_FIELDS.items():
        val = applicant.get(alias)
        if field_name == "full_name":
            val = normalize_full_name(val)
        payload[field_name] = _value_list(val)
    return MultiValueBusinessApplicant.model_validate(payload)


def _find_applicant(
    applicants: list[MultiValueBusinessApplicant],
    *,
    passport_number: str | None,
    full_name: str | None,
    birth_date: str | None,
    allow_name_birth_matching: bool = True,
    single_mrz: bool = False,
) -> MultiValueBusinessApplicant | None:
    from app.services.kie_output import name_token_set

    passport_key = _passport_key(passport_number)
    if passport_key:
        matches = [
            applicant
            for applicant in applicants
            if any(
                _passport_key(value) == passport_key
                for value in applicant.passport_number
                if value
            )
        ]
        if len(matches) == 1:
            return matches[0]

    identity_key = _identity_key(full_name, birth_date)
    if allow_name_birth_matching and all(identity_key):
        matches = [
            applicant
            for applicant in applicants
            if any(
                _identity_key(name, dob) == identity_key
                for name in applicant.full_name
                if name
                for dob in applicant.date_of_birth
                if dob
            )
        ]
        if len(matches) == 1:
            return matches[0]

    # Order-independent exact (then unique 1-to-1 fuzzy) name-token matching ONLY for letter applicants lacking passport_number
    from app.services.kie_output import fuzzy_name_tokens_match

    mrz_name_toks = name_token_set(full_name)
    if len(mrz_name_toks) >= 2:
        name_matches = [
            applicant
            for applicant in applicants
            if not any(v for v in applicant.passport_number if v)
            and any(name_token_set(name) == mrz_name_toks for name in applicant.full_name if name)
        ]
        if len(name_matches) == 1:
            return name_matches[0]
        if not name_matches:
            fuzzy_matches = [
                applicant
                for applicant in applicants
                if not any(v for v in applicant.passport_number if v)
                and any(fuzzy_name_tokens_match(name, full_name) for name in applicant.full_name if name)
            ]
            if len(fuzzy_matches) == 1:
                return fuzzy_matches[0]

    # Single MRZ-seeded applicant fallback (no passport_number and no full_name yet)
    if (
        single_mrz
        and len(applicants) == 1
        and not any(v for v in applicants[0].passport_number if v)
        and not any(v for v in applicants[0].full_name if v)
    ):
        return applicants[0]
    return None


def build_multi_source_output(
    mapped_target: dict[str, Any],
    passport_results: list[PassportMrzPageResult],
    catalog_mapper: BusinessCatalogMapper,
    *,
    base_output: MultiValueBusinessOutput | None = None,
    allow_name_birth_matching: bool = True,
    format_dates_dmy: bool = False,
) -> MultiValueBusinessOutput:
    note = mapped_target.get("n")
    note = note if isinstance(note, dict) else {}
    output = MultiValueBusinessOutput(
        note=MultiValueBusinessNote(
            note_number=_value_list(note.get("no")),
            sender_organization=_value_list(note.get("snd")),
            request_type_code=_value_list(note.get("rt")),
        ),
        applicants=[
            _from_student(item)
            for item in mapped_target.get("a", [])
            if isinstance(item, dict)
        ],
    )
    if base_output is not None:
        from app.services.kie_output import normalize_full_name

        output = base_output.model_copy(deep=True)
        for app in output.applicants:
            normalized_names: list[str | None] = []
            for name in app.full_name:
                norm = normalize_full_name(name)
                if norm and norm not in normalized_names:
                    normalized_names.append(norm)
            app.full_name = normalized_names or [None]

    from app.services.kie_output import is_usable_passport_mrz

    valid_mrz = [r for r in passport_results if is_usable_passport_mrz(r)]
    for result in valid_mrz:
        fields = result.fields
        full_name = _full_name(fields)
        passport_number = fields.get("document_number")
        birth_date = fields.get("birth_date")
        applicant = _find_applicant(
            output.applicants,
            passport_number=passport_number,
            full_name=full_name,
            birth_date=birth_date,
            allow_name_birth_matching=allow_name_birth_matching,
            single_mrz=(len(valid_mrz) == 1),
        )
        if applicant is None:
            applicant = _blank_applicant()
            output.applicants.append(applicant)

        gender, _ = catalog_mapper.map_value("gender", fields.get("sex"))
        nationality, _ = catalog_mapper.map_value(
            "nationality", fields.get("nationality")
        )
        document_code = (fields.get("document_code") or "").replace("<", "")[:1]
        passport_type, _ = catalog_mapper.map_value(
            "passport_type", document_code or None
        )

        from app.services.kie_output import date_candidates

        def _fmt_date(val: str | None) -> str | None:
            if not val or not format_dates_dmy:
                return val
            cands = date_candidates(val, prefer_dmy=True)
            return cands[0] if cands else val

        _add_value(applicant.full_name, full_name, field_name="full_name")
        _add_value(applicant.date_of_birth, _fmt_date(birth_date), field_name="date_of_birth")
        _add_value(applicant.gender, gender, field_name="gender")
        _add_value(applicant.nationality, nationality, field_name="nationality")
        _add_value(applicant.passport_number, passport_number, field_name="passport_number")
        _add_value(applicant.passport_type, passport_type, field_name="passport_type")
        _add_value(applicant.passport_expiration, _fmt_date(fields.get("expiry_date")), field_name="passport_expiration")

    return output
