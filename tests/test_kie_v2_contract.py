import json

from app.assets import asset_report
from app.services.kie_features import relation_features
from app.services.kie_semantic import build_re_semantic_text
from tools.prepare_kie_v2 import prepare

from app.core.config import Settings


def test_semantic_pair_marks_exact_source_and_keeps_training_header():
    text = "ALPHA NAME born 2000-01-01"
    entities = [
        {
            "entity_id": "n",
            "labels": ["FULL_NAME"],
            "text_spans": [{"start": 0, "end": 10, "text": "ALPHA NAME"}],
            "ocr_spans": [{"page_id": "p", "ocr_review_token_id": "n"}],
        },
        {
            "entity_id": "b",
            "labels": ["DATE_OF_BIRTH"],
            "text_spans": [{"start": 16, "end": 26, "text": "2000-01-01"}],
            "ocr_spans": [{"page_id": "p", "ocr_review_token_id": "b"}],
        },
    ]
    record = {
        "input": {
            "text": text,
            "pages": [
                {
                    "page_id": "p",
                    "case_page_order": 1,
                    "ocr_image": {"width": 100, "height": 100},
                    "tokens": [
                        {"ocr_review_token_id": "n", "bbox": [0, 0, 40, 10]},
                        {"ocr_review_token_id": "b", "bbox": [50, 0, 100, 10]},
                    ],
                }
            ],
        },
        "annotation": {
            "entities": entities,
            "subjects": [{"subject_id": "s", "kind": "APPLICANT", "anchor_entity_ids": ["n"]}],
        },
    }
    relation = {"entity_id": "b", "subject_id": "s", "field_key": "applicant.date_of_birth"}
    header, context = build_re_semantic_text(record, relation, relation_features(record, relation))
    assert header == (
        "field: applicant.date_of_birth | subject: APPLICANT | entity_label: DATE_OF_BIRTH | "
        "multi_applicant: no | same_page: yes | same_row: yes | page_delta: 0 | "
        "anchor: ALPHA NAME | entity: 2000-01-01"
    )
    assert (
        context == "[ANCHOR] ALPHA NAME [/ANCHOR] born [ENTITY:DATE_OF_BIRTH] 2000-01-01 [/ENTITY]"
    )


def test_offline_v2_package_is_idempotent_and_has_encoder_config(tmp_path):
    ser = tmp_path / "source_ser"
    re = tmp_path / "source_re"
    encoder = tmp_path / "encoder.json"
    ser.mkdir()
    re.mkdir()
    (re / "tokenizer").mkdir()
    for f in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
        "processor_config.json",
    ):
        (ser / f).write_text("{}")
    (re / "config.json").write_text(json.dumps({"architecture": "transformer_layout_re_v2"}))
    (re / "model.pt").write_bytes(b"unit weight bytes")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        (re / "tokenizer" / f).write_text("{}")
    encoder.write_text(json.dumps({"model_type": "xlm-roberta"}))
    output = tmp_path / "packaged"
    first = prepare(ser, re, encoder, output)
    assert prepare(ser, re, encoder, output) == first
    settings = Settings(
        _env_file=None,
        cpu_extraction_engine="ser_re",
        cpu_ser_model_dir=output / "ser",
        cpu_re_model_dir=output / "re",
    )
    checks = {i["name"]: i["ok"] for i in asset_report(settings, "extraction")}
    assert checks["re.encoder_config"] and checks["re.tokenizer.json"]
    (output / "re" / "encoder_config" / "config.json").unlink()
    assert not next(
        i for i in asset_report(settings, "extraction") if i["name"] == "re.encoder_config"
    )["ok"]
