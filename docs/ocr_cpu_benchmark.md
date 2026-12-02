# Real-data OCR CPU benchmark (no API/model changes)

These tools belong to **doc_tai_lieu**, the independent CPU repository. Do not
push the parent `tailieu` GPU repository to distribute them. No models are
bundled or downloaded by these tools. No production API is started/restarted.

Code goes through Git. Real PDFs, reviewed text/bboxes, `.env`, ZIP files,
model files and benchmark reports go through private file transfer. The CPU
repository already ignores `data/`, root `models/`, `output/`, archives and `.env`.

## What is exported and evaluated

The Windows export reads `annotation_documents`, `annotation_pages`, completed
`ocr_runs`, active `REVIEWED` `ocr_reviews` included for extraction, and their
reviewed tokens/ignored regions. It uses a read-only ODBC connection, SELECT
queries, rollback and close. It never creates schema or updates annotation rows.
Use an account with SELECT-only permissions when available.

If multiple OCR runs have active reviews for one page, the newest human review
is selected deterministically by review timestamp and ID. Original PDF checksums
must match the database. Images are copied byte-for-byte from the processed
image referenced by the review, with an exact dimension check. There is no
synthetic-document generation or augmentation.

The bundle contains `documents/`, `images/`, and `manifest.json` (review IDs,
text, bbox, source versions and asset hashes). It contains no `.env`, DB password,
server login, models or Python environment. The manifest and reports contain
real document content and must be treated as private data.

This first benchmark measures OCR on **already processed reviewed images**.
It does NOT measure PDF rendering, orientation, classification, SER/RE or JSON
extraction. This preserves the coordinate system used by the approved labels.
The original PDFs are included for a subsequent whole-pipeline test; their
page pixels must not be substituted into the reviewed coordinate system.

## 1. Windows: export with the existing annotation environment

After pushing this CPU repository, clone/pull it on the Windows annotation
server. In the commands below, run from the `doc_tai_lieu` checkout. Use the
annotation venv, which already has pyodbc/Pillow/PyMuPDF/python-dotenv:

```bat
cd C:\Users\Administrator\Downloads\Doc_van_ban\doc_tai_lieu
"..\tailieu\.venv313\Scripts\python.exe" -m tools.export_real_ocr_benchmark ^
  --source-env "..\tailieu\.env" ^
  --limit 10 ^
  --output-dir data\benchmark_ocr_real_v1 ^
  --dry-run
```

`ANNOTATION_STORAGE_DIR` is resolved against the SOURCE `.env` parent directory,
not the CPU checkout. Use `--storage-root "D:\actual\annotation_storage"` when
the real files have moved. `BULK_IMPORT_ROOT` is NOT searched by filename: the
exporter copies the specific storage keys/IDs and checksums referenced by the DB.
This avoids accidentally selecting a different PDF with the same filename.

Dry-run reads the DB and validates the real PDF/image/text/bbox assets but creates
no output. By default the tool also operates in dry-run mode. To check the DB
queries without accessing source files, replace `--dry-run` with `--check-db`.
SQL errors include their stage and SQLSTATE, with credentials redacted. SQL Server
`reviewed_at` DATETIMEOFFSET is selected as an ISO string to support pyodbc
drivers without a native `-155` output converter; this does not modify DB values.

To actually export:

```bat
"..\tailieu\.venv313\Scripts\python.exe" -m tools.export_real_ocr_benchmark ^
  --source-env "..\tailieu\.env" ^
  --limit 10 ^
  --output-dir data\benchmark_ocr_real_v1 ^
  --execute
```

Existing output is never overwritten. Use a new versioned directory for the next
export. Optional selection: repeat `--document-id UUID`, set `--seed 42`, filter
`--page-types DIPLOMATIC_NOTE APPLICANT_TABLE`, or add `--complete-only` to require
all PDF pages to have eligible reviews. Reported document/page counts are actual
counts: the exporter does not manufacture/repeat documents to reach ten.

The export prints fully reviewed document counts. A PDF with two reviewed pages
out of twenty is NOT a two-page document benchmark. Have at least some fully
reviewed, real two-page PDFs to evaluate the 5-7 second OCR target.

If export dependencies are missing, `requirements-benchmark-export.txt` lists
only the optional export requirements. No package install is performed by a tool.
The Microsoft SQL Server ODBC driver must be installed on that machine.

## 2. Package and transfer privately

```bat
"..\tailieu\.venv313\Scripts\python.exe" -m tools.ocr_benchmark_bundle pack ^
  --dataset-dir data\benchmark_ocr_real_v1 ^
  --archive data\transfer\ocr-benchmark-real-v1.zip

ssh nab@192.168.10.127 "mkdir -p /home/nab/doc_tai_lieu/data/transfer"
scp data\transfer\ocr-benchmark-real-v1.zip nab@192.168.10.127:/home/nab/doc_tai_lieu/data/transfer/
scp data\transfer\ocr-benchmark-real-v1.zip.sha256 nab@192.168.10.127:/home/nab/doc_tai_lieu/data/transfer/
```

The packer includes only verified manifest-listed assets; extra `.env` or unrelated
files make validation fail. It writes a SHA-256 sidecar. Packaging itself is
not encryption; transfer using SSH/SCP. No data is sent through Git.

On Linux, after pulling this CPU repository:

```bash
cd /home/nab/doc_tai_lieu
.venv-cpu/bin/python -m tools.ocr_benchmark_bundle unpack \
  --archive data/transfer/ocr-benchmark-real-v1.zip \
  --dataset-dir data/benchmark_ocr_real_v1
```

The destination must not exist. All file hashes are checked before extraction;
unsafe/duplicate ZIP paths, symlinks, unlisted files and oversized archives are
rejected. The transfer checksum is checked automatically if its sidecar exists.

## 3. Inspect assets without loading/downloading models

Review `config/ocr_cpu_benchmark.example.json`. The shared recognizer and baseline
detector paths use the existing CPU `.env` entries `OCR_RECOGNITION_MODEL_DIR` and
`OCR_DETECTION_MODEL_DIR`, falling back to root `models/ocr/...`. Verify that the
recognizer is the intended **phase3_v3** version, since the Windows annotation
`.env` may reference phase2_v2. Do not replace the CPU `.env` with the Windows one.

Candidate detectors must already be available locally at their configured paths.
Missing files produce an error, never an automatic model download. Validate and
run the baseline alone first so absent candidate models do not block that step:

```bash
.venv-cpu/bin/python -m tools.benchmark_ocr_cpu \
  --dataset-dir data/benchmark_ocr_real_v1 \
  --cases medium-paddle-t4 --dry-run
```

Dry-run verifies bundle and model file hashes. It does not import native inference
runtimes, instantiate models, access the DB, write reports or start an API.

## 4. Measured CPU run (only when ready)

```bash
.venv-cpu/bin/python -m tools.benchmark_ocr_cpu \
  --dataset-dir data/benchmark_ocr_real_v1 \
  --cases medium-paddle-t4 --warmup 2 --repeats 3 \
  --output-dir output/ocr_cpu_baseline_v1
```

Then run the candidates after their local artifacts are supplied. Omit `--cases`
to execute all configurations in the profile. Use a new output directory per run.
Each configuration gets a fresh worker process, fixed thread settings and hidden
CUDA devices. Paddle runs with `device=cpu`; ONNX Runtime uses only
`CPUExecutionProvider`. The existing GPU and CPU APIs are not called.

To isolate detector thread tuning, keep `threads: 4` (process OMP/MKL/OpenBLAS),
`recognizer_threads: 4`, the recognizer weights, batch size, detector image limit
and thresholds unchanged. Set only `detector_threads: 8` or `16` in each candidate
configuration. These stage-specific values control their separate inference
sessions; older profiles without these values retain the shared `threads` default.
Per-page logs and comparison reports include detector and recognition timings.
Run candidates sequentially, then compare with the completed four-thread report
using `tools.compare_ocr_cpu_benchmarks`; no production settings are changed.

The split adapter fixes detector image limits and uses the same recognizer across
detector cases. Its perspective crop and width-bucketed recognition are in RAM.
The baseline is the medium model through THIS same adapter, not a claim that it
reproduces every preprocessing option of the old production API byte-for-byte.

The adapter records image load separately, then BGR preparation, detector module
time (including its native pre/postprocessing), perspective crops and recognition
module time (including its pre/postprocessing). It performs no content crop,
second OCR pass or extra orientation inference. RAM RSS is sampled every 100 ms
after model initialization; short allocation peaks can be missed.

## 5. Optional local ONNX conversion; no implicit installation

Only after native baseline quality is checked, plan an export of the EXISTING
recognizer and a detector. Example recognizer path below must be the exact
phase3_v3 directory selected in step 3:

```bash
.venv-cpu/bin/python -m tools.export_ocr_onnx \
  --model-dir /home/nab/tailieu/output/ocr_recognition_latin_ppocrv5_mobile_phase3_v3/inference \
  --output-dir models/benchmark/recognition_onnx
```

Default is plan-only: no conversion, model initialization, directory creation or
download. Add `--execute` only when the local PaddleX/Paddle2ONNX converter is
installed and an explicit conversion is wanted. It refuses an existing output,
leaves source weights unchanged and records their hashes in `conversion.json`.
Conversion is not proof of accuracy or speed and does not quantize to INT8.

Conversion now invokes Paddle2ONNX directly with constant-folding plugin disabled;
it saves `export.log` and never invokes Polygraphy's automatic dependency installer.

If the trained recognizer's PIR graph contains unsupported `linear_v2`, re-export
the **best checkpoint from the same training run** with existing local PaddleOCR
source. Do not substitute `latest` or a different training phase to improve speed.
`requirements-ocr-export.txt` lists optional converter/source-export dependencies;
install these explicitly on the conversion machine if needed (the tools never
install packages themselves).
The compatibility export uses CPU FP32 MatMul/Add and primitive LayerNorm with its
trained scale/bias, and refuses partial/mismatched checkpoint parameter loads.

```bash
.venv-cpu/bin/python -m tools.export_ocr_checkpoint_onnx \
  --training-dir /home/nab/tailieu/output/ocr_recognition_latin_ppocrv5_mobile_phase3_v3 \
  --paddleocr-dir /home/nab/tailieu/third_party/PaddleOCR \
  --reference-model-dir /home/nab/tailieu/output/ocr_recognition_latin_ppocrv5_mobile_phase3_v3/inference \
  --dataset-dir data/benchmark_ocr_real_v1 \
  --output-dir models/benchmark/recognition_checkpoint_v1 \
  --execute
```

Omit `--execute` for a read-only plan. `best_accuracy.states` must identify the saved
best epoch. Checkpoint, configuration, dictionary, and original inference hashes
are recorded. Each stage has its own log; sources are never overwritten.
The tool compares original Paddle, CPU re-export, and ONNX probabilities and CTC
text on 24 real reviewed crops distributed across pages (no generated images).
Only after numerical and text parity passes does the ONNX provenance identify
the original inference model for cross-run comparison. This is sampled parity,
not proof of complete equivalence: the full reviewed OCR benchmark is still needed.
Set the benchmark profile's recognizer directory to the new output's `onnx/`
subdirectory. No production `.env` or models are replaced.

Export each chosen detector the same way to the directories in
`config/ocr_cpu_benchmark_onnx.example.json`. The exported directory must contain
`inference.onnx` and its PaddleX `inference.yml`/character metadata. The ONNX adapter
uses PaddleOCR/PaddleX 3.7's local `TextDetection`/`TextRecognition` ONNX engine;
it does not replace the trained alphabet with a generic recognizer.

```bash
.venv-cpu/bin/python -m tools.benchmark_ocr_cpu \
  --dataset-dir data/benchmark_ocr_real_v1 \
  --profile config/ocr_cpu_benchmark_onnx.example.json \
  --warmup 2 --repeats 3 --output-dir output/ocr_cpu_onnx_v1

.venv-cpu/bin/python -m tools.compare_ocr_cpu_benchmarks \
  --reports output/ocr_cpu_baseline_v1/summary.json output/ocr_cpu_onnx_v1/summary.json \
  --baseline-id medium-paddle-t4 --output output/ocr_cpu_comparison_v1.json
```

Cross-run comparison requires matching dataset hashes, host/platform, warmup and
repeats, and recognizer provenance. It does not automatically select/deploy a model.

## Evaluation and acceptance

Reports: one JSON/log per case, `summary.json` and `comparison.csv`. Initialization
and warmup are separate from measured latency. Timings use all repetitions;
quality uses only the first measured pass of each unique page, avoiding inflated
sample counts. Results contain raw reviewed/predicted text and are private.

- Measure mean/p50/p95 for detection, crop, recognition and total OCR.
- Micro CER/WER use NFC + whitespace normalization only: no accent stripping,
  case folding, digit repair, fuzzy matching or catalog mapping conceals errors.
- Text is matched spatially to reviewed segments; missing text is a deletion and
  unmatched predictions are insertions. Explicit review ignore boxes are honored.
- Segment exact rate and digit-containing-segment exact rate are reported. The
  latter is NOT a passport/date field metric. Business field accuracy needs field
  labels or manual comparison against the actual documents.
- IoU50 precision/recall is diagnostic because review segments may differ in
  granularity from detector lines. Inspect split/merged boxes in error records.
- Two-page OCR p95 is calculated only for fully reviewed real two-page documents.
  Otherwise the 7,000 ms speed goal is `NOT_EVALUATED`, never a false pass.
- The proposed relative quality gate allows at most +0.005 CER (0.5 percentage
  points), no regression in exact digit segments or spatial coverage. This is a
  comparison gate, NOT proof that an already weak baseline is production-ready.
- Check absolute error samples, names/accents/passport digits, memory stability
  after warmup and the target Windows VM separately before any deployment.

Real data on Linux and real models are prerequisites for a meaningful benchmark.
Local unit tests cover packaging/evaluation logic with tiny technical fixtures;
they do not generate dossiers, run inference or substitute for real-data results.
