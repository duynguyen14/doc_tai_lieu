"""Technical unit fixtures only; no real/synthetic dossier benchmark or model inference."""

import copy
import json
import sys
import zipfile
from types import SimpleNamespace

import pytest
from PIL import Image
from tools.ocr_benchmark_metrics import evaluate, normalize
from tools.ocr_benchmark_runtime import local_model, prepare_cases

from tools import benchmark_ocr_cpu as bench
from tools import export_real_ocr_benchmark as exporter
from tools import ocr_benchmark_bundle as bundle


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "documents").mkdir(parents=True)
    (root / "images").mkdir()
    # Not a valid PDF and never rendered: an opaque file for checksum unit tests.
    (root / "documents/d1.pdf").write_bytes(b"unit-test-asset-not-a-document")
    Image.new("RGB", (32, 16)).save(root / "images/p1.png")
    data = {
        "schema": bundle.SCHEMA,
        "source_kind": "human-reviewed-db",
        "documents": [{"id": "d1", "pdf": "documents/d1.pdf", "page_count": 1}],
        "pages": [
            {
                "id": "p1",
                "document_id": "d1",
                "page_number": 1,
                "image": "images/p1.png",
                "width": 32,
                "height": 16,
                "review_status": "REVIEWED",
                "review_id": "r1",
                "tokens": [{"text": "AB12", "bbox": [0, 0, 16, 8]}],
                "ignore_boxes": [[20, 0, 32, 8]],
            }
        ],
        "files": [
            {
                "path": p.relative_to(root).as_posix(),
                "size": p.stat().st_size,
                "sha256": bundle.digest(p),
            }
            for p in sorted(root.rglob("*"))
            if p.is_file()
        ],
    }
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return root, data


def test_bundle_roundtrip_and_corruption_detection(dataset, tmp_path):
    root, data = dataset
    archive = tmp_path / "data.zip"
    bundle.pack(root, archive)
    destination = tmp_path / "restored"
    bundle.unpack(archive, destination)
    assert bundle.verify(destination) == data
    (destination / "images/p1.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify(destination)


def test_bundle_rejects_secrets_and_archive_inside_dataset(dataset):
    root, _ = dataset
    with pytest.raises(ValueError, match="outside"):
        bundle.pack(root, root / "data.zip")
    (root / ".env").write_text("DB_PASSWORD=unit-test-secret")
    with pytest.raises(ValueError, match="Unexpected"):
        bundle.verify(root)


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "C:/windows", "images/../escape", "images\\p.png"]
)
def test_unsafe_paths_rejected(name):
    with pytest.raises(ValueError):
        bundle.relative_path(name)


def test_malicious_zip_creates_no_destination(dataset, tmp_path):
    root, _ = dataset
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("../escape.txt", "bad")
    destination = tmp_path / "destination"
    with pytest.raises(ValueError):
        bundle.unpack(archive, destination)
    assert not destination.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_review_geometry_cannot_silently_change(dataset):
    _, data = dataset
    data["pages"][0]["tokens"][0]["bbox"] = [0, 0, 33, 8]
    with pytest.raises(ValueError, match="outside"):
        bundle.validate_manifest(data)
    data["pages"][0]["tokens"][0]["bbox"] = [0, 0, 16, 8]
    data["pages"].append(copy.deepcopy(data["pages"][0]))
    with pytest.raises(ValueError, match="Multiple active"):
        bundle.validate_manifest(data)


def test_quality_preserves_digits_accents_and_penalizes_insertions(dataset):
    _, data = dataset
    page = data["pages"][0]
    perfect = [{"text": "AB12", "bbox": [0, 0, 16, 8]}]
    assert evaluate(page, perfect)["cer"] == 0
    wrong_digit = [{"text": "AB13", "bbox": [0, 0, 16, 8]}]
    score = evaluate(page, wrong_digit)
    assert score["cer"] == 0.25
    assert score["exact_digit_segments"] == 0
    extra = perfect + [{"text": "X", "bbox": [0, 10, 4, 16]}]
    assert evaluate(page, extra)["cer"] == 0.25
    ignored = perfect + [{"text": "ignored", "bbox": [20, 0, 32, 8]}]
    assert evaluate(page, ignored)["cer"] == 0
    assert normalize("E\u0301") == normalize("É")
    assert normalize("É") != normalize("E")


def test_latest_review_selection_is_deterministic_and_complete_only():
    latest = dict(
        document_id="d1",
        page_id="p1",
        page_number=1,
        page_count=2,
        page_type="OTHER",
        review_id="new",
    )
    older = {**latest, "review_id": "old"}
    second = {**latest, "page_id": "p2", "page_number": 2}
    chosen = exporter.choose_pages([latest, older, second], 10, 42, [], [], True)
    assert len(chosen) == 2
    assert chosen[0]["review_id"] == "new"
    assert exporter.choose_pages([latest], 10, 42, [], [], True) == []


def test_source_paths_cannot_escape_storage(tmp_path):
    with pytest.raises(ValueError):
        exporter.source_path(tmp_path, "..\\private.env")
    with pytest.raises(ValueError):
        exporter.source_path(tmp_path, "C:\\private.env")


def test_readonly_sql_connection_no_commit_and_no_secret_in_error(monkeypatch):
    calls = []

    class DbError(Exception):
        pass

    class Cursor:
        def execute(self, sql, *args):
            calls.append(sql)
            assert sql.lstrip().startswith("SELECT")
            assert all(word not in sql.upper() for word in ["UPDATE ", "INSERT ", "DELETE "])
            items = (
                [
                    {
                        "document_id": "d1",
                        "page_id": "p1",
                        "page_number": 1,
                        "page_count": 1,
                        "page_type": "OTHER",
                        "review_id": "r1",
                    }
                ]
                if sql == exporter.PAGES_SQL
                else [{"reviewed_text": "A"}]
            )
            self.description = [(key,) for key in items[0]]
            self.items = [tuple(row.values()) for row in items]

        def fetchall(self):
            return self.items

    class Connection:
        def cursor(self):
            return Cursor()

        def rollback(self):
            calls.append("rollback")

        def close(self):
            calls.append("close")

    def connect(value, **kwargs):
        assert kwargs["readonly"] is True and kwargs["autocommit"] is False
        assert "PWD={a}};secret}" in value
        return Connection()

    monkeypatch.setitem(sys.modules, "pyodbc", SimpleNamespace(connect=connect, Error=DbError))
    env = {"DB_SERVER": "test", "DB_NAME": "test", "DB_USER": "test", "DB_PASSWORD": "a};secret"}
    args = SimpleNamespace(limit=10, seed=42, document_id=[], page_types=[], complete_only=False)
    result = exporter.read_source(env, args)
    assert result[0]["source_tokens"][0]["reviewed_text"] == "A"
    assert calls[-2:] == ["rollback", "close"]

    def fail(*args, **kwargs):
        raise DbError("a};secret")

    monkeypatch.setitem(sys.modules, "pyodbc", SimpleNamespace(connect=fail, Error=DbError))
    with pytest.raises(RuntimeError) as exc:
        exporter.read_source(env, args)
    assert "a};secret" not in str(exc.value)


def test_build_export_preserves_exact_reviewed_image_and_dry_plan(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (32, 16)).save(source / "review.png")
    (source / "opaque.pdf").write_bytes(b"opaque-unit-asset-not-a-document")

    class Pdf:
        needs_pass = False
        page_count = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace(open=lambda _: Pdf()))
    record = dict(
        document_id="d1",
        page_id="p1",
        original_filename="source.pdf",
        pdf_relative_path="opaque.pdf",
        sha256=bundle.digest(source / "opaque.pdf"),
        page_count=1,
        page_number=1,
        page_type="OTHER",
        processed_image_relative_path="review.png",
        image_relative_path="wrong-original.png",
        processed_width=32,
        processed_height=16,
        width=100,
        height=100,
        review_id="r1",
        reviewed_at="2026-01-01",
        run_id="run1",
        model_name="source-model",
        model_version="source-version",
        orientation_angle=90,
        source_tokens=[
            dict(
                token_order=1,
                reviewed_text="AB12",
                x1=0,
                y1=0,
                x2=16,
                y2=8,
                include_in_extraction=True,
            )
        ],
    )
    data, sources = exporter.build_export([record], source, "test", 42)
    assert data["pages"][0]["width"] == 32
    assert sources["images/p1.png"] == (source / "review.png").resolve()
    assert not (tmp_path / "export").exists()
    record["processed_width"] = 31
    with pytest.raises(ValueError, match="coordinate"):
        exporter.build_export([record], source, "test", 42)


def model_fixture(path):
    path.mkdir()
    (path / "inference.yml").write_text("unit-test-placeholder")
    (path / "inference.json").write_text("{}")
    (path / "inference.pdiparams").write_bytes(b"unit-test-placeholder-not-a-model")
    return path


def test_preflight_rejects_missing_models_without_importing_runtime(tmp_path):
    with pytest.raises(ValueError, match="no download"):
        local_model({"name": "test", "dir": "missing"}, {}, tmp_path, "paddle_static")
    source = model_fixture(tmp_path / "model")
    native = local_model({"name": "test", "dir": str(source)}, {}, tmp_path, "paddle_static")
    assert native["files"]
    with pytest.raises(ValueError, match="inference.onnx"):
        local_model({"name": "test", "dir": str(source)}, {}, tmp_path, "onnxruntime")


def test_benchmark_dry_run_writes_nothing_and_imports_no_model(dataset, tmp_path, monkeypatch):
    root, _ = dataset
    source = model_fixture(tmp_path / "model")
    model = {"name": "test", "dir": str(source)}
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "baseline_id": "test",
                "recognizer": model,
                "configurations": [{"id": "test", "detector": model}],
            }
        )
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--dataset-dir",
            str(root),
            "--profile",
            str(profile),
            "--dry-run",
            "--output-dir",
            str(output),
        ],
    )
    before = set(sys.modules)
    bench.main()
    assert not output.exists()
    assert not ({"paddle", "paddleocr", "onnxruntime", "torch"} & (set(sys.modules) - before))


def test_two_page_goal_does_not_use_partial_document(dataset):
    _, data = dataset
    data["documents"][0]["page_count"] = 2
    score = evaluate(data["pages"][0], [{"text": "AB12", "bbox": [0, 0, 16, 8]}])
    row = {
        "status": "ok",
        "repeat": 0,
        "document_id": "d1",
        "quality": score,
        "timings": dict(prepare_ms=1, detection_ms=2, crop_ms=1, recognition_ms=2, ocr_total_ms=6),
    }
    summary = bench.summarize_rows(data, [row])
    assert summary["fully_reviewed_two_page_ocr_latency"]["count"] == 0
    result = {"config": {"id": "test"}, "status": "ok", **summary}
    assert (
        bench.comparison([result], "test", 7000, 0.005)[0]["two_page_speed_goal"] == "NOT_EVALUATED"
    )


def test_perspective_crop_handles_diamond_without_repeated_corners():
    pytest.importorskip("cv2")
    import numpy as np
    from tools.ocr_benchmark_runtime import crop_quad

    crop = crop_quad(
        np.full((24, 24, 3), 255, dtype=np.uint8), [[2, 12], [12, 2], [22, 12], [12, 22]]
    )
    assert crop.shape[0] > 1 and crop.shape[1] > 1
    assert crop.mean() > 250


def test_onnx_recognizer_provenance_matches_original_and_detects_tampering(tmp_path):
    native_dir = model_fixture(tmp_path / "native")
    native = local_model({"name": "rec", "dir": str(native_dir)}, {}, tmp_path, "paddle_static")
    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "inference.yml").write_bytes((native_dir / "inference.yml").read_bytes())
    (converted / "inference.onnx").write_bytes(b"unit-test-opaque-model-asset")
    (converted / "conversion.json").write_text(
        json.dumps(
            {
                "source_files": [
                    {"path": row["path"], "sha256": row["sha256"]} for row in native["files"]
                ],
                "onnx_sha256": bundle.digest(converted / "inference.onnx"),
            }
        )
    )
    onnx = local_model({"name": "rec", "dir": str(converted)}, {}, tmp_path, "onnxruntime")
    assert onnx["source_fingerprint"] == native["source_fingerprint"]
    (converted / "inference.onnx").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="provenance"):
        local_model({"name": "rec", "dir": str(converted)}, {}, tmp_path, "onnxruntime")


def test_profile_rejects_gpu_engine_and_invalid_thread_budget(tmp_path):
    source = model_fixture(tmp_path / "model")
    spec = {"name": "test", "dir": str(source)}
    config = {"id": "baseline", "detector": spec, "engine": "cuda"}
    profile = {"baseline_id": "baseline", "recognizer": spec, "configurations": [config]}
    with pytest.raises(ValueError, match="CPU engines"):
        prepare_cases(profile, {}, tmp_path, [])
    config.update(engine="paddle_static", threads=0)
    with pytest.raises(ValueError, match="threads"):
        prepare_cases(profile, {}, tmp_path, [])
    config.update(threads=4, detector_threads=129)
    with pytest.raises(ValueError, match="detector_threads"):
        prepare_cases(profile, {}, tmp_path, [])
    config.update(detector_threads=16, recognizer_threads=0)
    with pytest.raises(ValueError, match="recognizer_threads"):
        prepare_cases(profile, {}, tmp_path, [])
    config.update(recognizer_threads=4)
    case = prepare_cases(profile, {}, tmp_path, [])[0]
    assert (case["threads"], case["detector_threads"], case["recognizer_threads"]) == (4, 16, 4)


def test_conversion_plan_does_not_create_output_or_import_models(tmp_path, monkeypatch):
    from tools import export_ocr_onnx

    source = model_fixture(tmp_path / "native")
    output = tmp_path / "onnx"
    monkeypatch.setattr(
        sys, "argv", ["export", "--model-dir", str(source), "--output-dir", str(output)]
    )
    before = set(sys.modules)
    export_ocr_onnx.main()
    assert not output.exists()
    assert not ({"paddle", "paddleocr", "paddle2onnx"} & (set(sys.modules) - before))


def test_onnx_adapter_pins_cpu_and_restores_width_sorted_crop_order(tmp_path, monkeypatch):
    import numpy as np

    pytest.importorskip("cv2")
    from tools.ocr_benchmark_runtime import SplitCpuOcr

    calls = []

    class Det:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def predict(self, image):
            return [
                {
                    "dt_polys": [
                        [[0, 0], [20, 0], [20, 5], [0, 5]],
                        [[0, 8], [5, 8], [5, 13], [0, 13]],
                    ]
                }
            ]

        def close(self):
            pass

    class Rec:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def predict(self, images, **kwargs):
            return [{"rec_text": str(image.shape[1]), "rec_score": 0.9} for image in images]

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(TextDetection=Det, TextRecognition=Rec)
    )
    case = {
        "engine": "onnxruntime",
        "threads": 4,
        "detector_threads": 16,
        "recognizer_threads": 4,
        "batch_size": 2,
        "limit_side_len": 1280,
        "detector": {"name": "test-det", "dir": str(tmp_path)},
        "recognizer": {"name": "test-rec", "dir": str(tmp_path)},
    }
    engine = SplitCpuOcr(case)
    predictions, timing = engine.predict(Image.fromarray(np.zeros((16, 32, 3), dtype=np.uint8)))
    assert [p["text"] for p in predictions] == ["20", "5"]
    assert all(c["device"] == "cpu" for c in calls)
    assert all(c["engine_config"]["providers"] == ["CPUExecutionProvider"] for c in calls)
    assert [c["cpu_threads"] for c in calls] == [16, 4]
    assert [c["engine_config"]["intra_op_num_threads"] for c in calls] == [16, 4]
    assert timing["ocr_total_ms"] >= timing["recognition_ms"]
    engine.close()


def test_export_cli_defaults_to_dry_run_and_never_prints_credentials(tmp_path, monkeypatch, capsys):
    source_env = tmp_path / ".env"
    source_env.write_text("DB_NAME=test\nDB_PASSWORD=do-not-print-unit-secret\n")
    output = tmp_path / "output"
    data = {
        "documents": [{"fully_reviewed": True}],
        "pages": [{"tokens": [1]}],
        "files": [{"size": 12}],
    }
    monkeypatch.setattr(exporter, "read_source", lambda *_: [])
    monkeypatch.setattr(exporter, "build_export", lambda *_: (data, {}))
    monkeypatch.setattr(
        sys, "argv", ["export", "--source-env", str(source_env), "--output-dir", str(output)]
    )
    exporter.main()
    text = capsys.readouterr().out
    assert "DRY RUN" in text
    assert "do-not-print-unit-secret" not in text
    assert not output.exists()


def test_incomplete_quality_cannot_pass_relative_gate(dataset):
    _, data = dataset
    score = evaluate(data["pages"][0], [{"text": "AB12", "bbox": [0, 0, 16, 8]}])
    timing = dict(prepare_ms=1, detection_ms=2, crop_ms=1, recognition_ms=2, ocr_total_ms=6)
    summary = bench.summarize_rows(
        data,
        [{"status": "ok", "repeat": 0, "document_id": "d1", "quality": score, "timings": timing}],
    )
    result = {"config": {"id": "test"}, "status": "ok", **summary}
    result["expected_unique_pages"] = 2
    assert (
        bench.comparison([result], "test", 7000, 0.005)[0]["quality_vs_baseline"] == "NOT_EVALUATED"
    )


def test_sql_error_preserves_sqlstate_and_redacts_both_password_encodings():
    env = {"DB_PASSWORD": "a};secret", "DB_USER": "tester"}
    error = Exception("42000", "Login failed for user 'tester'; a};secret {a}};secret}")
    message = exporter.sql_error(error, env, "connect")
    assert "SQLSTATE=42000" in message
    assert "connect" in message
    assert "tester" not in message
    assert "a};secret" not in message and "a}};secret" not in message
    date_error = Exception("ODBC SQL type -155 is not yet supported", "HY106")
    assert "SQLSTATE=HY106" in exporter.sql_error(date_error, {}, "read reviewed pages")


def test_sql_query_casts_datetimeoffset_without_changing_review_sort():
    assert "CONVERT(varchar(40), v.reviewed_at, 127) AS reviewed_at" in exporter.PAGES_SQL
    assert "ORDER BY v.reviewed_at DESC, v.id DESC" in exporter.PAGES_SQL


def test_db_check_does_not_read_source_files_or_export(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    env.write_text("DB_NAME=test\n")
    pages = [{"document_id": "d1", "source_tokens": [1, 2]}]
    monkeypatch.setattr(exporter, "read_source", lambda *_: pages)

    def forbidden(*args):
        raise AssertionError("DB check must not read/export documents")

    monkeypatch.setattr(exporter, "build_export", forbidden)
    monkeypatch.setattr(exporter, "write_export", forbidden)
    monkeypatch.setattr(sys, "argv", ["export", "--source-env", str(env), "--check-db"])
    exporter.main()
    assert '"db_queries_ok": true' in capsys.readouterr().out


def test_gpu_vs_cpu_ocr_comparison_tracks_token_parity_and_cer_delta():
    from tools.benchmark_ocr_gpu_reference import compare_page_predictions

    page = {
        "id": "p1",
        "document_id": "d1",
        "tokens": [
            {"bbox": [0, 0, 100, 20], "text": "HANOI 2026"},
            {"bbox": [0, 30, 100, 50], "text": "PASSPORT"},
        ],
    }
    gpu_preds = [
        {"bbox": [0, 0, 100, 20], "text": "HANOI 2026", "confidence": 0.99},
        {"bbox": [0, 30, 100, 50], "text": "PASSPORT", "confidence": 0.98},
    ]
    cpu_preds = [
        {"bbox": [1, 0, 100, 20], "text": "HANOI 2026", "confidence": 0.99},
        {"bbox": [0, 30, 100, 50], "text": "PASSP0RT", "confidence": 0.95},
    ]
    result = compare_page_predictions(page, gpu_preds, cpu_preds)
    assert result["matched_tokens_iou50"] == 2
    assert result["exact_text_matches"] == 1
    assert result["gpu_cer"] == 0.0
    assert result["cer_delta_cpu_minus_gpu"] > 0.0
    assert len(result["text_diffs"]) == 1
    assert result["text_diffs"][0]["cpu_text"] == "PASSP0RT"


def test_preprocess_orientation_bgr_returns_expected_chw_shape():
    from tools.benchmark_vision_twopass import preprocess_orientation_bgr

    img = Image.new("RGB", (400, 600), color=(128, 64, 32))
    tensor = preprocess_orientation_bgr(img)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype.name == "float32"
