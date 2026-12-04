# Document Extraction CPU

Project inference độc lập, chỉ chạy CPU trên Linux/Windows x64. Không cần DB,
CUDA, vLLM, dataset train hay repository cha khi triển khai. Có thể copy nguyên
thư mục này sang repository Git riêng. Model và bộ wheel không đưa lên Git.

`app/models/` là code Python bắt buộc phải commit; `/models/` ở gốc là trọng số
model và được ignore. Nếu clone bị thiếu `app/models`, kiểm tra `.gitignore`
đã dùng `/models/` thay vì `models/`, rồi commit bổ sung toàn bộ `app/models/*.py`.

Chọn phần trích xuất bằng `CPU_EXTRACTION_ENGINE=llm` (mặc định) hoặc `ser_re`,
rồi restart. Cấu hình, model, timing và giới hạn của engine thử nghiệm xem tại
[docs/extraction_engines.md](docs/extraction_engines.md).

Tool export dữ liệu thật đã review từ Windows, chuyển gói riêng qua SCP và
benchmark OCR CPU/Paddle/ONNX được hướng dẫn tại
[docs/ocr_cpu_benchmark.md](docs/ocr_cpu_benchmark.md). Đây là công cụ offline
riêng; không thay đổi API production, không tự tải model hoặc sửa DB.

Luồng giữ cùng prompt short-key v8, tokenizer, reconstruction, MRZ parser,
catalog alias/fuzzy và JSON mảng của production:

Mặc định `OCR_ENABLE_MKLDNN=false` để tránh lỗi Paddle 3.3.x
`ConvertPirAttribute2RuntimeAttribute` trong oneDNN khi chạy CPU. OCR và
orientation đều nhận cấu hình này; warm-up vẫn được giữ để phát hiện lỗi sớm.


