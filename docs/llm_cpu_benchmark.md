# Student GGUF F32/F16 versus production GPU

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

## F16 and NUMA experiment on the dual Xeon Gold 6138 host

The source safetensors must all be F16 for this experiment. The exporter checks
headers and rejects F32/BF16 source tensors rather than silently rounding them.
GGUF F16 permits F32 normalization vectors, but no quantized tensors. Preserving
weight values does not guarantee identical inference across runtimes.

```bash
.venv-cpu/bin/python -m tools.export_student_gguf \
  --model-dir /home/nab/tailieu/output/student_extractor_qwen3_1_7b_augmented_v9/merged_model \
  --llama-dir third_party/llama.cpp --outtype f16 \
  --output-dir models/benchmark/student_gguf_f16_v1 --execute

.venv-cpu/bin/python -m tools.benchmark_student_f16_sweep \
  --dataset-file /home/nab/tailieu/data/training/gemma3_270m_augmented_v9/test.jsonl \
  --model-dir /home/nab/tailieu/output/student_extractor_qwen3_1_7b_augmented_v9/merged_model \
  --gguf-dir models/benchmark/student_gguf_f16_v1 \
  --llama-server third_party/llama.cpp/build-cpu-f32/bin/llama-server \
  --gpu-project-root /home/nab/tailieu \
  --output-dir output/student_llama_f16_v1 --execute
```

The sweep runs four five-record pilots serially: 16/16 threads unbound with
automatic loading; then 8/16 and 16/16 threads pinned to physical cores 0-15 and
memory node 0; finally 16/16 threads on cores 20-35 and memory node 1. The host has
32 GB on node 0 and 64 GB on node 1, so both placements are measured. Confirm the
host topology first; these presets target this server,
not the 8-vCPU Windows VM. `numactl` is required for both CPU and memory placement.
The pinned trials use `--load-mode none` to allocate private local weights rather
than reuse mmap pages already cached on another NUMA node. No global cache drop.
All trials keep F32 KV caches, Flash Attention off, greedy generation, identical
token IDs, 8192 context, 512 maximum output tokens and the same quality gate.

The fastest quality-passing pilot gets a full test run. If none passes, the fastest
is still measured on all 41 records for diagnosis and is explicitly not eligible
for deployment. A five-record pilot cannot establish production quality. Reports
include the exact command, precision, thread counts, placement, source hashes,
prompt/generation timings and field-by-field regressions. No API is replaced.
Use `--resume` to reuse complete trials only when their exact server configuration,
dataset checksum, model provenance and quality/reference checks match. Incomplete
trial directories are not overwritten. Sequential port checks allow TIME_WAIT
connections left by the stopped owned server and still reject active listeners.
