# Document Extraction CPU

Project inference độc lập, chỉ chạy CPU trên Linux/Windows x64. Không cần DB,
CUDA, vLLM, dataset train hay repository cha khi triển khai. Có thể copy nguyên
thư mục này sang repository Git riêng. Model và bộ wheel không đưa lên Git.

`app/models/` là code Python bắt buộc phải commit; `/models/` ở gốc là trọng số
model và được ignore. Nếu clone bị thiếu `app/models`, kiểm tra `.gitignore`
đã dùng `/models/` thay vì `models/`, rồi commit bổ sung toàn bộ `app/models/*.py`.

Luồng giữ cùng prompt short-key v8, tokenizer, reconstruction, MRZ parser,
catalog alias/fuzzy và JSON mảng của production:

Mặc định `OCR_ENABLE_MKLDNN=false` để tránh lỗi Paddle 3.3.x
`ConvertPirAttribute2RuntimeAttribute` trong oneDNN khi chạy CPU. OCR và
orientation đều nhận cấu hình này; warm-up vẫn được giữ để phát hiện lỗi sớm.


