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

### Confidence cho từng giá trị (API CPU)

`POST /api/v1/document-extractions` trả các option dạng object thay cho chuỗi:

```json
{
  "passport_number": [
    {"value": "AA111111", "confidence_score": 0.62},
    {"value": "BB222222", "confidence_score": 0.55}
  ]
}
```

Ví dụ trên chỉ minh họa schema. Client/C# cần đổi từ `List<string>` sang danh
sách object có `value` và `confidence_score`. Các trường không có dữ liệu vẫn
giữ option `{ "value": null, "confidence_score": null }`. `pages` giữ schema cũ.
`POST /api/v1/document-extractions/grounded` giữ nguyên tọa độ và thêm
`confidence_score` trên từng `GroundedFieldValue`. Hai API lấy điểm từ cùng
nguồn kết quả; bản thường giữ nguyên người, các option và thứ tự nguồn cũ.
Debug vẫn giữ output chuỗi nội bộ, kèm điểm trong `grounded_output`.

Điểm là min các điểm model áp dụng cho bằng chứng đang được giữ lại:

- Công hàm: OCR của các token nguồn, SER của entity, RE/Pointer khi quan hệ do
  model dự đoán; thêm điểm phân loại vai trò người nếu Pointer đã dùng nó.
- Tờ khai: YOLO detector và các token OCR của vùng trường đó.
- MRZ: detector và điểm OCR trung bình MRZ đang có sẵn (đây là điểm chung của
  vùng MRZ, chưa có điểm OCR riêng cho từng trường MRZ).

Không lấy tọa độ, điểm fuzzy danh mục, checksum hoặc `score=1.0` do quy tắc
tự gán làm điểm model. Thiếu một điểm cần thiết, điểm không hợp lệ hoặc giá trị
chỉ từ LLM/fallback không có confidence thật thì trả `null`, không tự gán 1.0.
Các phép chuẩn hóa và ghép danh tính theo quy tắc không có xác suất riêng.
Đây là điểm tổng hợp chưa hiệu chỉnh, không phải xác suất giá trị cuối đúng.
Không cộng điểm giữa các lần nhắc, không chọn/loại option theo confidence;
giá trị trùng vẫn giữ bằng chứng đầu tiên/nguồn ưu tiên như trước.

Loại hộ chiếu đầu ra dùng mã nghiệp vụ `1/2/3`; cơ quan gửi văn bản dùng MA từ
danh mục 224 cơ quan. Quy tắc MRZ theo nước cấp, alias/fuzzy và cách giữ các mã
chưa phân biệt được xem tại [docs/business_catalog_mapping.md](docs/business_catalog_mapping.md).


