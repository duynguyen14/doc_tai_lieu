import copy
import io
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from tools.export_ocr_checkpoint_onnx import (
    MetadataUnpickler,
    best_metadata,
    export_config,
    primitive_layer_norm,
    primitive_linear,
)
from tools.validate_ocr_onnx import ctc_text, sample_crops


def test_best_metadata_requires_saved_best_epoch(tmp_path):
    p = tmp_path / "best_accuracy.states"
    p.write_bytes(pickle.dumps({"epoch": 78, "best_model_dict": {"best_epoch": 78, "acc": 0.58}}))
    assert best_metadata(tmp_path)["epoch"] == 78
    p.write_bytes(pickle.dumps({"epoch": 90, "best_model_dict": {"best_epoch": 78}}))
    with pytest.raises(ValueError, match="best epoch"):
        best_metadata(tmp_path)


def test_metadata_never_loads_pickle_classes():
    with pytest.raises(ValueError, match="primitive"):
        MetadataUnpickler(io.BytesIO(pickle.dumps(ValueError))).load()


def test_export_config_replaces_stale_resume_without_mutating_source(tmp_path):
    config = {
        "Global": {"checkpoints": "old-phase", "use_gpu": True},
        "Architecture": {"algorithm": "SVTR_LCNet", "Head": {"name": "MultiHead"}},
        "PostProcess": {"name": "CTCLabelDecode"},
    }
    original = copy.deepcopy(config)
    result = export_config(
        config, tmp_path / "best_accuracy", tmp_path / "native", tmp_path / "dict"
    )
    assert config == original
    assert result["Global"]["checkpoints"] == str(tmp_path / "best_accuracy")
    assert result["Global"]["pretrained_model"] == ""
    assert result["Global"]["use_gpu"] is False
    assert result["Global"]["distributed"] is False


def test_export_primitives_keep_linear_bias_and_layernorm_affine_weights(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "paddle",
        SimpleNamespace(
            matmul=np.matmul,
            add=np.add,
            mean=lambda x, axis, keepdim: np.mean(x, axis=tuple(axis), keepdims=keepdim),
            rsqrt=lambda x: 1 / np.sqrt(x),
        ),
    )
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    w = np.arange(8, dtype=np.float32).reshape(4, 2)
    b = np.array([3.0, -2.0], dtype=np.float32)
    np.testing.assert_allclose(primitive_linear(x, w, b), x @ w + b)
    scale = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    bias = np.array([1.0, -3.0, 2.0, 4.0], dtype=np.float32)
    expected = (x - x.mean(-1, keepdims=True)) / np.sqrt(
        x.var(-1, keepdims=True) + 1e-5
    ) * scale + bias
    np.testing.assert_allclose(primitive_layer_norm(x, [4], scale, bias), expected, rtol=1e-6)
    assert not np.allclose(expected, primitive_layer_norm(x, [4]))


def test_real_crop_selection_covers_pages_and_ctc_preserves_repeated_characters():
    pages = [{"id": "a", "tokens": [1, 2, 3]}, {"id": "b", "tokens": [4, 5]}]
    assert [(p["id"], t) for p, t in sample_crops({"pages": pages}, 4)] == [
        ("a", 1),
        ("b", 4),
        ("a", 2),
        ("b", 5),
    ]
    scores = np.eye(3)[[1, 1, 0, 1, 2, 2]][None]
    assert ctc_text(scores, ["", "A", "B"]) == "AAB"
