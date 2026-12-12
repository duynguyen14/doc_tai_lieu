from __future__ import annotations

import re
from typing import Any

from app.schemas.production_extraction import (
    MultiValueBusinessApplicant,
    MultiValueBusinessNote,
    MultiValueBusinessOutput,
    PassportMrzPageResult,
)
from app.schemas.visa_form_reading import VisaFormPageReading
from app.services.business_catalog import (
    BusinessCatalogMapper,
    normalize_catalog_alias,
    decision_values,
)

# Priority groups:
# - Identity & passport fields: Passport (MRZ) -> Note -> Visa Application Form
# - Visa request fields:        Visa Application Form -> Note
IDENTITY_PASSPORT_FIELDS = frozenset(
    {
        "full_name",
        "date_of_birth",
        "gender",
        "nationality",
        "passport_number",
        "passport_type",
        "passport_issue_date",
        "passport_expiration",
    }
)
VISA_REQUEST_FIELDS = frozenset(
    {
        "visa_type",
        "number_of_entries",
        "entry_date",
        "exit_date",
        "proposed_place_of_visa_collection",
        "port_of_entry",
        "job_title",
        "organization",
        "occupation",
    }
)
# Mapping from VisaFormFieldReading.field_code -> MultiValueBusinessApplicant field name
VISA_FORM_TO_APPLICANT_FIELD = {
    "full_name": "full_name",
    "date_of_birth": "date_of_birth",
    "gender": "gender",
    "nationality": "nationality",
    "passport_number": "passport_number",
    "passport_expiration": "passport_expiration",
    "number_of_entries": "number_of_entries",
    "entry_date": "entry_date",
    "exit_date": "exit_date",
    "collection_place": "proposed_place_of_visa_collection",
    "sponsor_name": "organization",
}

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


def _add_value(
    values: list[str | None],
    value: str | None,
    *,
    field_name: str = "",
    prepend: bool = False,
) -> None:
    from app.services.kie_output import clean_field_value, distinct_value_key

    cleaned = clean_field_value(field_name, value) if field_name else (str(value).strip() if value is not None else None)
    if not cleaned:
        if not values:
            values.append(None)
        return
    new_key = distinct_value_key(field_name, cleaned)
    values[:] = [item for item in values if item is not None]
    if prepend:
        values[:] = [
            item for item in values if distinct_value_key(field_name, item) != new_key
        ]
        values.insert(0, cleaned)
    else:
        if not any(distinct_value_key(field_name, item) == new_key for item in values):
            values.append(cleaned)


def _repair_ctc_stuttered_date(cleaned: str) -> str | None:
    """Repair a single CTC-duplicated digit in a 5-digit year (e.g. 10/08/20028 -> 10/08/2028) when unique."""
    match = re.search(r"(?<!\d)(\d{1,2})([/\-.])(\d{1,2})\2(\d{5})(?!\d)", cleaned)
    if not match:
        return None
    day_s, sep, mon_s, year5 = match.groups()
    valid_years: set[str] = set()
    for idx in range(len(year5) - 1):
        if year5[idx] == year5[idx + 1]:
            cand_year = year5[:idx] + year5[idx + 1 :]
            if 1900 <= int(cand_year) <= 2099:
                valid_years.add(cand_year)
    if len(valid_years) == 1:
        repaired_year = next(iter(valid_years))
        return f"{day_s}{sep}{mon_s}{sep}{repaired_year}"
    return None


def normalize_visa_form_field(
    field_name: str,
    raw_text: str,
    catalog_mapper: BusinessCatalogMapper,
    *,
    format_dates_dmy: bool = True,
) -> list[str]:
    from app.services.kie_output import CODE_FIELDS, DATE_FIELDS, date_candidates, normalize_full_name

    cleaned = " ".join((raw_text or "").split()).strip()
    if not cleaned:
        return []
    if field_name in CODE_FIELDS:
        return decision_values(catalog_mapper.map_decision(field_name, cleaned))
    if field_name in DATE_FIELDS:
        cands = date_candidates(cleaned, prefer_dmy=format_dates_dmy)
        if not cands:
            repaired = _repair_ctc_stuttered_date(cleaned)
            if repaired:
                cands = date_candidates(repaired, prefer_dmy=format_dates_dmy)
        return [cands[0]] if cands else []
    if field_name == "full_name":
        norm = normalize_full_name(cleaned)
        if norm:
            # Strip stray trailing footnote digits from form fields (e.g. "NAME 3")
            norm = re.sub(r"(?:\s+\d+)+$", "", norm).strip()
        return [norm] if norm else []
    if field_name == "passport_number":
        pp = _passport_key(cleaned)
        return [pp] if len(pp) >= 5 else []
    return [cleaned]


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
    visa_form_results: list[VisaFormPageReading] | None = None,
    allow_name_birth_matching: bool = True,
    format_dates_dmy: bool = False,
    catalog_mapping=None,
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
    if catalog_mapping is not None:
        for entry in catalog_mapping.entries:
            if entry.status != 'AMBIGUOUS':
                continue
            destination = output.note if entry.applicant_index is None else (
                output.applicants[entry.applicant_index - 1] if 0 < entry.applicant_index <= len(output.applicants) else None)
            if destination is not None and hasattr(destination, entry.field):
                setattr(destination, entry.field, list(dict.fromkeys(item['code'] for item in entry.candidates if item.get('code'))) or [None])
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
        type_decision = catalog_mapper.map_passport_fields(fields)
        passport_types = decision_values(type_decision)

        from app.services.kie_output import date_candidates

        def _fmt_date(val: str | None) -> str | None:
            if not val or not format_dates_dmy:
                return val
            cands = date_candidates(val, prefer_dmy=True)
            return cands[0] if cands else val

        # Identity & passport fields: Passport (MRZ) has highest priority -> prepend ahead of Note
        _add_value(applicant.full_name, full_name, field_name="full_name", prepend=True)
        _add_value(applicant.date_of_birth, _fmt_date(birth_date), field_name="date_of_birth", prepend=True)
        _add_value(applicant.gender, gender, field_name="gender", prepend=True)
        _add_value(applicant.nationality, nationality, field_name="nationality", prepend=True)
        _add_value(applicant.passport_number, passport_number, field_name="passport_number", prepend=True)
        for passport_type in reversed(passport_types):
            _add_value(applicant.passport_type, passport_type, field_name="passport_type", prepend=True)
        _add_value(applicant.passport_expiration, _fmt_date(fields.get("expiry_date")), field_name="passport_expiration", prepend=True)

    # Merge VISA_APPLICATION_FORM pages:
    # - Identity & passport fields: append AFTER Passport & Note (prepend=False)
    # - Visa request fields:        prepend AHEAD OF Note (prepend=True)
    for page in visa_form_results or []:
        extracted: dict[str, list[str]] = {}
        for fld in page.fields:
            app_field = VISA_FORM_TO_APPLICANT_FIELD.get(fld.field_code)
            if not app_field:
                continue
            vals = normalize_visa_form_field(
                app_field,
                fld.raw_text,
                catalog_mapper,
                format_dates_dmy=format_dates_dmy,
            )
            if vals:
                extracted.setdefault(app_field, []).extend(vals)
        if not extracted.get("full_name") and not extracted.get("passport_number"):
            continue
        vf_pp = extracted["passport_number"][0] if extracted.get("passport_number") else None
        vf_name = extracted["full_name"][0] if extracted.get("full_name") else None
        vf_dob = extracted["date_of_birth"][0] if extracted.get("date_of_birth") else None
        applicant = _find_applicant(
            output.applicants,
            passport_number=vf_pp,
            full_name=vf_name,
            birth_date=vf_dob,
            allow_name_birth_matching=allow_name_birth_matching,
            single_mrz=False,
        )
        # Fallback for Visa Form: unique 1-to-1 match by (fuzzy name + exact birth_date) when passport has 1-char OCR typo
        if applicant is None and vf_name and vf_dob:
            from difflib import SequenceMatcher
            from app.services.kie_output import fuzzy_name_tokens_match

            vf_pp_key = _passport_key(vf_pp)
            nb_matches = []
            for cand in output.applicants:
                dob_ok = any((d or "").strip() == vf_dob for d in cand.date_of_birth if d)
                name_ok = any(fuzzy_name_tokens_match(n, vf_name) for n in cand.full_name if n)
                if not (dob_ok and name_ok):
                    continue
                cand_pps = [_passport_key(p) for p in cand.passport_number if p]
                if vf_pp_key and cand_pps:
                    if not any(SequenceMatcher(None, vf_pp_key, cp).ratio() >= 0.75 for cp in cand_pps):
                        continue
                nb_matches.append(cand)
            if len(nb_matches) == 1:
                applicant = nb_matches[0]
        if applicant is None:
            applicant = _blank_applicant()
            output.applicants.append(applicant)
        for app_field, vals in extracted.items():
            is_visa_req = app_field in VISA_REQUEST_FIELDS
            for val in (reversed(vals) if is_visa_req else vals):
                _add_value(
                    getattr(applicant, app_field),
                    val,
                    field_name=app_field,
                    prepend=is_visa_req,
                )

    return output
