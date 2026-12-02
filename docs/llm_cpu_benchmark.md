# Student GGUF F32 versus production GPU

This experiment changes neither production backend nor OCR. It uses the existing
merged Qwen3-1.7B weights and the existing 41-record test split. No model download,
quantization, prompt repair, constrained decoding, or synthetic documents are used.
Private data, GGUF weights, llama.cpp source, binaries, and reports are ignored by Git.

Use an existing local official llama.cpp checkout and record its commit. Build its
`llama-server` with CPU only (GGML_CUDA=OFF, GGML_VULKAN=OFF), Release, native CPU
instructions. CMake is a build-only dependency. Keep conversion requirements separate
from the runtime environment; do not blindly upgrade Torch to a converter's latest
requirements when the installed version already handles this architecture.

Export on Linux from the same model directory served by vLLM:

```bash
.venv-cpu/bin/python -m tools.export_student_gguf \
  --model-dir /home/nab/tailieu/output/student_extractor_qwen3_1_7b_augmented_v9/merged_model \
  --llama-dir third_party/llama.cpp \
  --output-dir models/benchmark/student_gguf_f32_v1 --execute
```

The tool records source/target hashes, checks the Qwen3 architecture, verifies all
GGUF tensors are F32, and rehashes the source after export. Default is plan-only.

```bash
.venv-cpu/bin/python -m tools.benchmark_student_llama \
  --dataset-file /home/nab/tailieu/data/training/gemma3_270m_augmented_v9/test.jsonl \
  --model-dir /home/nab/tailieu/output/student_extractor_qwen3_1_7b_augmented_v9/merged_model \
  --gguf-dir models/benchmark/student_gguf_f32_v1 \
  --llama-server third_party/llama.cpp/build-cpu-f32/bin/llama-server \
  --gpu-project-root /home/nab/tailieu --gpu-url http://127.0.0.1:8005 \
  --cpu-port 18005 --threads 16 --batch-threads 16 \
  --max-new-tokens 512 --output-dir output/student_llama_f32_v1 --execute
```

Without `--execute`, preflight loads only the local tokenizer and validates files;
it does not initialize a model, start a server, make inference calls, or write output.
The executable must already exist. The tool starts a loopback-only CPU process on
an unused port, with F32 K/V caches, no GPU layers, no Flash Attention, and no context
shifting. Only that owned subprocess is stopped in the cleanup handler.

The GPU model path must match. On local Linux, listener/engine process identities
are recorded before/after the benchmark, and source timestamps must precede their
start times. vLLM's `ModelCard.created` is response metadata, not a model-load time.
The same HF-rendered non-thinking prompt IDs go to both engines. GGUF tokenization
is independently compared against HF first. Context overflow is rejected. GPU
requests use a unique `cache_salt` (vLLM must support it); CPU prompt reuse is disabled.
Startup and a one-token real-prompt warmup are excluded from measured request times.
Generation is greedy, with no grammar constraints or value normalization.

Reports are written after each pair: `records.jsonl` (raw results, labels and all
differences), `summary.json`, and `first_5_summary.json` for the same first five cases.
The complete dataset is evaluated once; repeats require a separate output directory.
CPU native timings separate prompt processing and generation; HTTP wall times are
available for both engines. This is LLM-only, excluding OCR and PDF preprocessing.

The quality gate rejects any expected field the GPU got right but CPU gets wrong,
new schema/truncation failures, or lost applicant-count correctness. A failing gate
returns exit code 2 after completing the comparison. Aggregate F1 improvement cannot
hide a per-field regression. Identical GPU output can still be wrong against labels.
No test can guarantee all future documents; all changed fields require inspection,
and production backend remains unchanged regardless of the benchmark result.
