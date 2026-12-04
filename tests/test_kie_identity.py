"""Identity/ownership invariants. These small unit fixtures are not training documents."""

from app.services.kie_identity import constrain_relations, resolve_identities
from app.services.kie_relation import discover_identity_records


def make_record(rows):
    entities, tokens = [], []
    for index, (label, text, box) in enumerate(rows):
        eid = f"e{index}"
        entities.append(
            {
                "entity_id": eid,
                "labels": [label],
                "confidence": 0.99,
                "text_spans": [{"start": index * 50, "end": index * 50 + len(text), "text": text}],
                "ocr_spans": [
                    {
                        "page_id": "p",
                        "ocr_review_token_id": eid,
                        "start": 0,
                        "end": len(text),
                        "text": text,
                    }
                ],
            }
        )
        tokens.append({"ocr_review_token_id": eid, "bbox": box, "text": text})
    return {
        "input": {
            "text": " ".join(r[1] for r in rows),
            "pages": [
                {
                    "page_id": "p",
                    "case_page_order": 1,
                    "ocr_image": {"width": 600, "height": 500},
                    "tokens": tokens,
                }
            ],
        },
        "annotation": {"entities": entities, "subjects": []},
    }


def grid():
    return {"p": [{"x": [0, 200, 400, 600], "y": [0, 100, 200, 300], "method": "RULED_GRID"}]}


def test_wrapped_names_and_relatives_stay_in_their_cells():
    r = make_record(
        [
            ("FULL_NAME", "ALPHA BETA", [10, 20, 150, 40]),
            ("FULL_NAME", "GAMMA", [10, 55, 150, 75]),
            ("FULL_NAME", "OTHER RELATIVE", [210, 25, 350, 45]),
            ("PASSPORT_NUMBER", "P100", [410, 25, 550, 45]),
            ("FULL_NAME", "DELTA EPSILON", [10, 120, 150, 140]),
            ("PASSPORT_NUMBER", "P200", [410, 125, 550, 145]),
            ("FULL_NAME", "SIGNATORY", [10, 350, 150, 375]),
        ]
    )
    x = resolve_identities(r, grid())
    assert len(x.people) == 2
    names = [e for e in r["annotation"]["entities"] if "component_entity_ids" in e]
    assert len(names) == 1 and [s["text"] for s in names[0]["text_spans"]] == [
        "ALPHA BETA",
        "GAMMA",
    ]
    assert "e2" in x.suppressed
    assert any(i["entity_id"] == "e6" for i in x.unresolved)
    assert x.owners["e3"] == {"person_1"} and x.owners["e5"] == {"person_2"}


def test_same_name_with_different_passports_remains_two_records():
    r = make_record(
        [
            ("FULL_NAME", "SAME NAME", [10, 20, 150, 40]),
            ("PASSPORT_NUMBER", "P100", [410, 25, 550, 45]),
            ("FULL_NAME", "SAME NAME", [10, 120, 150, 140]),
            ("PASSPORT_NUMBER", "P200", [410, 125, 550, 145]),
        ]
    )
    x = resolve_identities(r, grid())
    assert len(x.people) == 2
    assert x.owners["e1"] != x.owners["e3"]


def test_name_mentions_alone_never_inflate_applicants():
    r = make_record(
        [
            ("FULL_NAME", "NAME NAME", [10, 20, 150, 40]),
            ("FULL_NAME", "NAME NAME", [10, 120, 150, 140]),
        ]
    )
    x = resolve_identities(r)
    assert x.people == [] and len(x.unresolved) == 2


def test_same_passport_merges_source_records_and_keeps_provenance():
    r = make_record(
        [
            ("FULL_NAME", "FIRST VERSION", [10, 20, 150, 40]),
            ("PASSPORT_NUMBER", "P 100", [410, 25, 550, 45]),
            ("FULL_NAME", "SECOND VERSION", [10, 120, 150, 140]),
            ("PASSPORT_NUMBER", "P100", [410, 125, 550, 145]),
        ]
    )
    x = resolve_identities(r, grid())
    assert len(x.people) == 1 and len(x.people[0]["identity_evidence"]) == 2


def test_no_passport_record_can_be_supported_by_name_and_birth():
    r = make_record(
        [
            ("FULL_NAME", "FIRST NAME", [10, 20, 150, 40]),
            ("DATE_OF_BIRTH", "2001-01-01", [410, 25, 550, 45]),
            ("FULL_NAME", "SECOND NAME", [10, 120, 150, 140]),
            ("DATE_OF_BIRTH", "2002-01-01", [410, 125, 550, 145]),
        ]
    )
    assert len(resolve_identities(r, grid()).people) == 2


def test_competing_re_links_are_unresolved_even_if_both_scores_are_high():
    r = make_record([])
    x = resolve_identities(r)
    links = [
        {
            "entity_id": "birth",
            "field_key": "applicant.date_of_birth",
            "subject_id": s,
            "score": 0.999,
            "decision": "LINK",
        }
        for s in ("person_1", "person_2")
    ]
    constrain_relations(links, x)
    assert all(r["decision"] == "UNRESOLVED" for r in links)
    assert x.unresolved[0]["reason"] == "COMPETING_PERSON_OWNERS"


def test_overlapping_table_regions_do_not_duplicate_the_same_physical_records():
    r = make_record(
        [
            ("FULL_NAME", "FIRST PERSON", [10, 20, 150, 40]),
            ("DATE_OF_BIRTH", "2001-01-01", [210, 25, 350, 45]),
            ("PASSPORT_NUMBER", "P100", [410, 25, 550, 45]),
            ("FULL_NAME", "SECOND PERSON", [10, 120, 150, 140]),
            ("DATE_OF_BIRTH", "2002-01-01", [210, 125, 350, 145]),
            ("PASSPORT_NUMBER", "P200", [410, 125, 550, 145]),
        ]
    )
    partial = {"x": [0, 200, 400], "y": [0, 100, 200, 300], "method": "RULED_GRID"}
    x = resolve_identities(r, {"p": [partial, *grid()["p"]]})
    assert len(x.people) == 2
    assert x.owners["e0"] == x.owners["e1"] == x.owners["e2"]
    assert x.owners["e3"] == x.owners["e4"] == x.owners["e5"]


def test_semantic_identity_requires_unique_name_not_highest_probability():
    r = make_record(
        [
            ("FULL_NAME", "ALPHA PERSON", [10, 20, 150, 40]),
            ("FULL_NAME", "BETA PERSON", [10, 80, 150, 100]),
            ("PASSPORT_NUMBER", "P100", [410, 200, 550, 220]),
        ]
    )
    r["annotation"]["subjects"] = []
    x = resolve_identities(r)

    class Model:
        architecture = "transformer_layout_re_v2"
        threshold = 0.96

        def predict(self, record, relations, features):
            return [0.999, 0.98]

    discover_identity_records(r, x, Model(), 100)
    assert x.people == []

    class Unique(Model):
        def predict(self, record, relations, features):
            return [0.999, 0.10]

    discover_identity_records(r, x, Unique(), 100)
    assert len(x.people) == 1 and set(x.people[0]["anchor_entity_ids"]) == {"e0", "e2"}


def test_repeated_name_birth_records_on_different_pages_are_one_identity():
    rows = [
        ("FULL_NAME", "SAME PERSON", [10, 20, 150, 40]),
        ("DATE_OF_BIRTH", "2000-01-25", [410, 25, 550, 45]),
    ]
    r = make_record(rows)
    other = make_record(rows)
    page = other["input"]["pages"][0]
    page["page_id"] = "q"
    page["case_page_order"] = 2
    for t in page["tokens"]:
        t["ocr_review_token_id"] = "q_" + t["ocr_review_token_id"]
    for e in other["annotation"]["entities"]:
        e["entity_id"] = "q_" + e["entity_id"]
        for span in e["ocr_spans"]:
            span["page_id"] = "q"
            span["ocr_review_token_id"] = "q_" + span["ocr_review_token_id"]
    r["input"]["pages"].append(page)
    r["annotation"]["entities"].extend(other["annotation"]["entities"])
    x = resolve_identities(r, {"p": grid()["p"], "q": grid()["p"]})
    assert len(x.people) == 1
    assert any(
        i["method"] == "EXACT_NAME_BIRTH_ACROSS_PAGES" for i in x.people[0]["identity_evidence"]
    )
