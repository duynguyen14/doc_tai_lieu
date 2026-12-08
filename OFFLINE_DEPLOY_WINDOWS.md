# Hướng dẫn triển khai Offline trên Windows Server (CPU Only - Python 3.13 x64)

Gói này đã đóng gói đầy đủ để chạy **100% Offline trên Windows x64 (Python 3.13.x)**:
- Toàn bộ source code mới nhất `app/`, `tools/`, `config/` (đã bao gồm bản vá ánh xạ ngược `bbox` PDF gốc + ghép ngày xuống dòng theo cột + alias `UAE`/`MAKE` + giữ nguyên `sender_organization`).
- Toàn bộ **102 thư viện Python (`.whl`) cho Windows AMD64 Python 3.13** trong `wheelhouse/` (kèm `manifest.json` kiểm tra SHA-256).
- Toàn bộ **models** đang chạy production trong `models/` (Page Classifier, OCR OpenVINO Det/Rec, Orientation ONNX + Paddle fallback, Passport MRZ, SER v2 + OpenVINO IR, RE v2, Applicant Role Classifier).
- File `.env` cấu hình sẵn toàn bộ đường dẫn tương đối (`models/...`), chỉnh số luồng/core CPU và bật/tắt LLM fallback trực tiếp trong `.env`.

## Cách cài đặt & chạy (2 bước)

1. Giải nén file `doc_extraction_cpu_offline_win_py313_20261204.zip` ra một thư mục (ví dụ `D:\doc_extraction_cpu_offline`).
2. Mở Command Prompt / PowerShell trong thư mục vừa giải nén (hoặc double-click):
   - Chạy **`install_offline.bat`** → tự tạo `.venv-cpu`, kiểm tra SHA-256 của 102 wheel, cài đặt offline không cần Internet và kiểm tra đủ toàn bộ model.
   - Chạy **`run_offline.bat`** → khởi động toàn bộ stack:
     - MRZ: `127.0.0.1:18007`
     - OCR: `127.0.0.1:18001`
     - API chính: `0.0.0.0:18002`

## Các API sau khi khởi động (`http://<server-ip>:18002`)
- `POST /api/v1/document-extractions` — Trích xuất JSON chuẩn (mảng giá trị, ngày `dd/MM/yyyy`).
- `POST /api/v1/document-extractions/grounded` — Trích xuất kèm tọa độ `bbox` theo hệ tọa độ PDF gốc để highlight trên Frontend.
- `POST /api/v1/document-extractions/debug` — Đầy đủ timings, trang, MRZ, entities, relations.

*(Lưu ý: Nếu Windows Server báo thiếu Visual C++ Redistributable cho `torch`/`openvino`, cài sẵn gói `vc_redist.x64.exe` của Microsoft.)*
