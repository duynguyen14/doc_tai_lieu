"""Small schema fixtures, not generated documents or model benchmark inputs."""

import copy
import json
import sys
from types import SimpleNamespace

import pytest
from tools.benchmark_student_llama import freeze_records, paired_diff, score, summarize
from tools.export_student_gguf import (
    inspect_f32,
    inspect_float,
    model_inventory,
    source_tensor_types,
)

from tools import benchmark_student_llama as benchmark


def target(number="unit-A"):
    return {"n": {"no": number, "snd": None, "rt": None}, "a": []}


def scored(value, expected, stopped=True):
    result = score(json.dumps(value), expected, stopped)
    result.update(elapsed_ms=100, generated_tokens=20)
    return result


def test_unchanged_wrong_output_is_not_mistaken_for_ground_truth_accuracy():
    expected = target("correct")
    gpu = scored(target("wrong"), expected)
    cpu = scored(target("wrong"), expected)
    row = {"id": "unit", "gpu": gpu, "cpu": cpu, "diff": paired_diff(gpu, cpu, expected)}
    summary = summarize([row])
    assert summary["identical_json"] == 1
    assert summary["backends"]["cpu"]["field_f1"] < 1
    assert summary["no_regression_gate"] == "PASS_ON_TEST_SET"


def test_regression_gate_does_not_allow_improvement_to_hide_new_wrong_field():
    expected = target("correct")
    expected["n"]["snd"] = "sender"
    before = copy.deepcopy(expected)
    before["n"]["snd"] = "wrong"
    after = copy.deepcopy(expected)
    after["n"]["no"] = "new-wrong"
    gpu, cpu = scored(before, expected), scored(after, expected)
    row = {"id": "unit", "gpu": gpu, "cpu": cpu, "diff": paired_diff(gpu, cpu, expected)}
    summary = summarize([row])
    assert summary["field_regressions"] == 1
    assert summary["field_improvements"] == 1
    assert summary["backends"]["gpu"]["field_f1"] == summary["backends"]["cpu"]["field_f1"]
    assert summary["no_regression_gate"] == "FAIL_DO_NOT_DEPLOY"


def test_valid_json_cut_at_token_limit_cannot_pass_schema_gate():
    expected = target()
    gpu, cpu = scored(expected, expected), scored(expected, expected, False)
    assert cpu["json_valid"] is True and cpu["schema_valid"] is False
    assert paired_diff(gpu, cpu, expected)["new_invalid"] is True


def test_gguf_inspection_rejects_quantized_tensor(tmp_path, monkeypatch):
    fake = SimpleNamespace(
        tensors=[SimpleNamespace(tensor_type=SimpleNamespace(name="Q8_0"), n_elements=4)]
    )
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=lambda _: fake))
    with pytest.raises(ValueError, match="F32"):
        inspect_f32(tmp_path / "model.gguf", tmp_path)


def test_f16_allows_f32_norms_but_rejects_quantized_weights(tmp_path, monkeypatch):
    fake = SimpleNamespace(
        tensors=[
            SimpleNamespace(tensor_type=SimpleNamespace(name=name), n_elements=4)
            for name in ["F16", "F32"]
        ]
    )
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=lambda _: fake))
    assert inspect_float(tmp_path / "unit.gguf", tmp_path, "f16")["parameters"] == 8
    fake.tensors[0].tensor_type.name = "Q8_0"
    with pytest.raises(ValueError, match="F16"):
        inspect_float(tmp_path / "unit.gguf", tmp_path, "f16")


def test_source_dtype_check_reads_headers_not_model_weights(tmp_path):
    import struct

    header = json.dumps(
        {"norm": {"dtype": "F32"}, "matrix": {"dtype": "F16"}, "__metadata__": {}}
    ).encode()
    (tmp_path / "unit.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    assert source_tensor_types(tmp_path) == {"F32": 1, "F16": 1}


def test_numa_placement_requires_local_allocation_and_keeps_f32_kv(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark.shutil, "which", lambda _: "/usr/bin/numactl")
    args = SimpleNamespace(
        numa_node=0,
        cpu_cores="0-15",
        load_mode="auto",
        llama_server=tmp_path / "llama-server",
        cpu_port=18005,
        threads=8,
        batch_threads=16,
        context=8192,
    )
    with pytest.raises(ValueError, match="load-mode none"):
        benchmark.server_command(args, tmp_path / "unit.gguf")
    args.load_mode = "none"
    command = benchmark.server_command(args, tmp_path / "unit.gguf")
    assert command[:3] == ["/usr/bin/numactl", "--physcpubind=0-15", "--membind=0"]
    assert command[command.index("-ctk") + 1] == command[command.index("-ctv") + 1] == "f32"
    assert command[command.index("-ngl") + 1] == "0"
    args.cpu_cores = "0; echo unsafe"
    with pytest.raises(ValueError, match="numeric"):
        benchmark.server_command(args, tmp_path / "unit.gguf")


def test_pilot_selection_prioritizes_quality_and_marks_diagnostic_fallback():
    from tools.benchmark_student_f16_sweep import choose_profile

    failed = {"name": "fast", "mean_ms": 1, "no_regression_gate": "FAIL_DO_NOT_DEPLOY"}
    passed = {"name": "slower", "mean_ms": 2, "no_regression_gate": "PASS_ON_TEST_SET"}
    assert choose_profile([failed, passed]) == (passed, True)
    assert choose_profile([failed]) == (failed, False)


def test_private_port_check_allows_time_wait_but_rejects_live_listener():
    import socket

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        with pytest.raises(OSError):
            benchmark.ensure_private_port(port)
        with socket.create_connection(("127.0.0.1", port), timeout=2) as peer:
            accepted, _ = listener.accept()
            accepted.close()
            assert peer.recv(1) == b""
    benchmark.ensure_private_port(port)


def test_source_inventory_covers_separate_hf_chat_template(tmp_path):
    (tmp_path / "chat_template.jinja").write_text("unit-template")
    before = model_inventory(tmp_path)
    assert before[0]["path"] == "chat_template.jinja"
    (tmp_path / "chat_template.jinja").write_text("changed-template")
    assert before != model_inventory(tmp_path)


def test_gpu_identity_uses_process_start_and_never_records_api_keys(tmp_path, monkeypatch):
    from pathlib import Path

    proc = tmp_path / "proc"
    (proc / "101/task/101").mkdir(parents=True)
    (proc / "stat").write_text("btime 1000\n")
    fields = ["S"] + ["0"] * 18 + ["250"] + ["0"] * 5
    (proc / "101/stat").write_text("101 (gpu server with spaces) " + " ".join(fields))
    (proc / "101/comm").write_text("python\n")
    (proc / "101/cmdline").write_bytes(b"python\0--dtype\0bfloat16\0--api-key\0unit-secret\0")
    (proc / "101/task/101/children").write_text("")
    monkeypatch.setattr(
        benchmark,
        "Path",
        lambda value: proc / str(value)[6:] if str(value).startswith("/proc/") else Path(value),
    )
    monkeypatch.setattr(benchmark.os, "sysconf", lambda _: 100, raising=False)
    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout='LISTEN 0 2048 127.0.0.1:8005 0.0.0.0:* users:(("python",pid=101,fd=12))\n'
        ),
    )
    first = benchmark.gpu_process_snapshot("http://127.0.0.1:8005")
    assert first == benchmark.gpu_process_snapshot("http://127.0.0.1:8005")
    assert first[0]["started_unix"] == 1002.5
    assert first[0]["dtype"] == "bfloat16"
    assert "unit-secret" not in json.dumps(first)
    assert "api-key" not in json.dumps(first)


def test_frozen_eval_does_not_put_assistant_answer_in_prompt(tmp_path):
    path = tmp_path / "test.jsonl"
    from app.schemas.student_extraction import STUDENT_SCHEMA_VERSION

    path.write_text(
        json.dumps(
            {
                "id": "unit",
                "schema_version": STUDENT_SCHEMA_VERSION,
                "messages": [
                    {"role": "user", "content": "opaque-unit-input"},
                    {"role": "assistant", "content": json.dumps(target("answer-must-not-leak"))},
                ],
            }
        )
    )

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return messages[0]["content"] + "<assistant>"

        def __call__(self, prompt, **kwargs):
            return {"input_ids": [1, 2]}

    records = freeze_records(path, Tokenizer(), 10, 8)
    assert "answer-must-not-leak" not in records[0]["prompt"]
    assert records[0]["expected"]["n"]["no"] == "answer-must-not-leak"
    with pytest.raises(ValueError, match="truncate"):
        freeze_records(path, Tokenizer(), 9, 8)


def test_quantized_gguf_inspection_accepts_q8_0_and_rejects_other_types(tmp_path, monkeypatch):
    from tools.quantize_student_gguf import inspect_quantized

    fake = SimpleNamespace(
        tensors=[
            SimpleNamespace(tensor_type=SimpleNamespace(name=name), n_elements=4)
            for name in ["Q8_0", "F32", "F16"]
        ]
    )
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=lambda _: fake))
    result = inspect_quantized(tmp_path / "student-q8_0.gguf", tmp_path, "Q8_0")
    assert result["parameters"] == 12
    assert result["tensor_types"] == {"Q8_0": 1, "F32": 1, "F16": 1}

    fake.tensors[0].tensor_type.name = "F16"
    with pytest.raises(ValueError, match="Q8_0"):
        inspect_quantized(tmp_path / "student-q8_0.gguf", tmp_path, "Q8_0")

    fake.tensors[0].tensor_type.name = "Q4_K"
    with pytest.raises(ValueError, match="Q8_0"):
        inspect_quantized(tmp_path / "student-q8_0.gguf", tmp_path, "Q8_0")


def test_validate_gguf_export_separates_unquantized_from_q8_0(tmp_path):
    from tools.ocr_benchmark_bundle import digest

    gguf_file = tmp_path / "student-q8_0.gguf"
    gguf_file.write_bytes(b"unit-q8-gguf")
    export = {
        "output_type": "Q8_0",
        "quantization": "Q8_0",
        "gguf_filename": "student-q8_0.gguf",
        "tensor_types": {"Q8_0": 197, "F32": 113},
        "source_f16_sha256": "abc123",
        "gguf_sha256": digest(gguf_file),
    }
    with pytest.raises(ValueError, match="allow-quantized"):
        benchmark.validate_gguf_export(export, tmp_path, allow_quantized=False)

    precision, path = benchmark.validate_gguf_export(export, tmp_path, allow_quantized=True)
    assert precision == "Q8_0"
    assert path == gguf_file

    del export["source_f16_sha256"]
    with pytest.raises(ValueError, match="source_f16_sha256"):
        benchmark.validate_gguf_export(export, tmp_path, allow_quantized=True)


def test_three_way_summary_tracks_baseline_diff_and_field_breakdown():
    expected = target("123/26")
    expected["n"]["snd"] = "Embassy A"
    gpu_val = copy.deepcopy(expected)
    f16_val = copy.deepcopy(expected)
    f16_val["n"]["snd"] = "Embassy A (wrong)"
    q8_val = copy.deepcopy(expected)
    q8_val["n"]["no"] = "999/26"

    gpu = scored(gpu_val, expected)
    base = scored(f16_val, expected)
    cpu = scored(q8_val, expected)
    row = {
        "id": "rec-1",
        "gpu": gpu,
        "cpu": cpu,
        "baseline": base,
        "expected": expected,
        "diff": paired_diff(gpu, cpu, expected),
        "diff_vs_baseline": paired_diff(base, cpu, expected),
    }
    summary = summarize([row])
    assert summary["vs_baseline"]["identical_json"] == 0
    assert summary["vs_baseline"]["field_regressions"] == 1
    assert summary["vs_baseline"]["regression_fields"] == ["no"]
    assert summary["vs_baseline"]["field_improvements"] == 1
    assert summary["vs_baseline"]["improvement_fields"] == ["snd"]
    assert summary["vs_baseline"]["no_regression_gate"] == "FAIL_DO_NOT_DEPLOY"
    assert summary["field_breakdown"]["cpu"]["no"]["correct"] == 0
    assert summary["field_breakdown"]["cpu"]["snd"]["correct"] == 1
    assert summary["field_breakdown"]["baseline"]["no"]["correct"] == 1
    assert summary["field_breakdown"]["baseline"]["snd"]["correct"] == 0


def test_process_memory_snapshot_parses_proc_status(tmp_path, monkeypatch):
    from pathlib import Path

    proc = tmp_path / "proc" / "4242"
    proc.mkdir(parents=True)
    (proc / "status").write_text("Name:\tllama-server\nVmHWM:\t 2048000 kB\nVmRSS:\t 1900000 kB\n")
    monkeypatch.setattr(
        benchmark,
        "Path",
        lambda value: tmp_path / str(value)[1:] if str(value).startswith("/proc/") else Path(value),
    )
    snap = benchmark.process_memory_snapshot(4242)
    assert snap == {
        "pid": 4242,
        "vm_hwm_kb": 2048000,
        "vm_hwm_mib": 2000.0,
        "rss_kb": 1900000,
        "rss_mib": 1855.47,
    }


def test_server_command_supports_kv_flash_attn_and_ngram_speculative(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark.shutil, "which", lambda _: "/usr/bin/numactl")
    args = SimpleNamespace(
        numa_node=1,
        cpu_cores="20-35",
        load_mode="none",
        llama_server=tmp_path / "llama-server",
        cpu_port=18005,
        threads=16,
        batch_threads=16,
        context=4096,
        kv_type="f16",
        flash_attn="on",
        spec_type="ngram-simple",
        spec_ngram_n=3,
        spec_ngram_m=16,
    )
    cmd = benchmark.server_command(args, tmp_path / "student-q8_0.gguf")
    assert cmd[cmd.index("-ctk") + 1] == "f16"
    assert cmd[cmd.index("-ctv") + 1] == "f16"
    assert cmd[cmd.index("--flash-attn") + 1] == "on"
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-simple"
    assert cmd[cmd.index("--spec-ngram-simple-size-n") + 1] == "3"
    assert cmd[cmd.index("--spec-ngram-simple-size-m") + 1] == "16"


def test_common_prefix_ids_finds_shared_instruction_prefix():
    rows = [
        {"prompt_ids": [10, 20, 30, 100, 101]},
        {"prompt_ids": [10, 20, 30, 200, 201]},
        {"prompt_ids": [10, 20, 30, 300]},
    ]
    assert benchmark.common_prefix_ids(rows) == [10, 20, 30]
    assert benchmark.common_prefix_ids(rows[:1]) == []
