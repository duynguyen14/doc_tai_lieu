# Hướng dẫn triển khai Offline (CPU Only - Linux x86_64, Python 3.12)

Gói này đã bao gồm đầy đủ:
- Source code `app/`, `tools/`, `config/`
- Toàn bộ model đang chạy production trong `./models/` (Page Classifier, OCR OpenVINO Det/Rec, Orientation ONNX + Paddle fallback, Passport MRZ, SER v2 + OpenVINO IR, RE v2, Applicant Role Classifier)
- Toàn bộ thư viện Python (`.whl`) và mã kiểm tra SHA-256 trong `./wheelhouse/`
- File `.env` cấu hình sẵn toàn bộ đường dẫn tương đối (`models/...`), chỉnh số core/thread và bật/tắt LLM fallback trực tiếp trong `.env`.

## Cách 1: Chạy trực tiếp bằng Python venv (không cần Internet)

Yêu cầu máy đích: Linux x86_64, Python 3.12 (và các gói hệ thống cơ bản `libgomp1`, `libgl1`, `libglib2.0-0` nếu máy tối giản).

```bash
unzip doc_extraction_cpu_offline_*.zip
cd doc_extraction_cpu_offline
chmod +x install_offline.sh run_offline.sh

# Cài đặt toàn bộ thư viện offline từ ./wheelhouse và kiểm tra model
./install_offline.sh

# Chạy toàn bộ stack (MRZ:18007, OCR:18001, API:18002)
./run_offline.sh
```

Chạy ngầm (background):
```bash
nohup ./run_offline.sh </dev/null >logs/cpu_stack.log 2>&1 &
```

## Cách 2: Build Docker offline (nếu máy đích đã có sẵn base image `python:3.12-slim-bookworm`)

```bash
docker build -f Dockerfile.offline -t document-extraction-cpu:offline .
docker compose up -d
```

## Các API sau khi khởi động (`http://<server-ip>:18002`)
- `POST /api/v1/document-extractions` — Trích xuất JSON chuẩn (mảng giá trị, ngày `dd/MM/yyyy`).
- `POST /api/v1/document-extractions/grounded` — Trích xuất kèm tọa độ `bbox`, số trang, kích thước PDF gốc (đã ánh xạ ngược xoay/crop/scale để highlight trên PDF gốc).
- `POST /api/v1/document-extractions/debug` — Đầy đủ timings, trang, MRZ, entities, relations.
