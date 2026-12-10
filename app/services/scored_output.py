"""Attach source scores without changing identities, values, options or source priority."""

from app.schemas.production_extraction import (
    ScoredBusinessApplicant,
    ScoredBusinessNote,
    ScoredBusinessOutput,
    ScoredFieldValue,
)
from app.services.kie_output import distinct_value_key


def scored_output(output, grounded=None):
    def values_for(field, values, source):
        candidates = getattr(source, field, []) if source is not None else []
        return [
            ScoredFieldValue(
                value=value,
                confidence_score=next(
                    (
                        item.confidence_score
                        for item in candidates
                        if value is not None
                        and distinct_value_key(field, item.value)
                        == distinct_value_key(field, value)
                    ),
                    None,
                ),
            )
            for value in values
        ]

    def matched_person(person):
        candidates = grounded.applicants if grounded is not None else []
        passport_keys = {
            distinct_value_key("passport_number", value)
            for value in person.passport_number
            if value
        }
        for field in ("passport_number", "full_name"):
            keys = {distinct_value_key(field, value) for value in getattr(person, field) if value}
            if not keys:
                continue
            matches = [
                candidate
                for candidate in candidates
                if keys.intersection(
                    distinct_value_key(field, item.value) for item in getattr(candidate, field)
                )
            ]
            if field == "full_name":
                matches = [
                    candidate
                    for candidate in matches
                    if not passport_keys
                    or not candidate.passport_number
                    or passport_keys.intersection(
                        distinct_value_key("passport_number", item.value)
                        for item in candidate.passport_number
                    )
                ]
                births = {value for value in person.date_of_birth if value}
                matches = [
                    candidate
                    for candidate in matches
                    if not births
                    or not candidate.date_of_birth
                    or births.intersection(item.value for item in candidate.date_of_birth)
                ]
            if len(matches) == 1:
                return matches[0]
            if field == "passport_number" and matches:
                return None
        # Never borrow a score from the same array index or an ambiguous identity.
        return None

    note_source = grounded.note if grounded is not None else None
    applicants = []
    for person in output.applicants:
        source = matched_person(person)
        applicants.append(
            ScoredBusinessApplicant(
                **{
                    field: values_for(field, getattr(person, field), source)
                    for field in ScoredBusinessApplicant.model_fields
                }
            )
        )
    return ScoredBusinessOutput(
        note=ScoredBusinessNote(
            **{
                field: values_for(field, getattr(output.note, field), note_source)
                for field in ScoredBusinessNote.model_fields
            }
        ),
        applicants=applicants,
        pages=output.pages,
    )
