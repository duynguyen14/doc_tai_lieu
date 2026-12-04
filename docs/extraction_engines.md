# Chọn engine trích xuất bằng `.env`

Project CPU-only (`doc_tai_lieu`) giữ hai API POST dành cho client:

- `/api/v1/document-extractions`: JSON nghiệp vụ, mọi giá trị là mảng, danh mục là mã.
- `/api/v1/document-extractions/debug`: kết quả, cảnh báo và timing chi tiết.

Body multipart/base64 và API key giữ nguyên. API chính vẫn ở cổng 18002; OCR ở
18001, MRZ ở 18007. SER/RE chạy CPU trong process API, không mở cổng mới.

## Chọn engine

```dotenv
CPU_EXTRACTION_ENGINE=llm
```

`llm` là mặc định khi thiếu biến mới. Nếu có `CPU_LLAMA_SERVER_URL`, dùng
llama-server như cấu hình cũ; nếu không có, dùng Transformers CPU như cũ. Prompt,
tokenizer, cấu hình llama, mapping và merge của nhánh này giữ nguyên.

```dotenv
CPU_EXTRACTION_ENGINE=ser_re
CPU_SER_MODEL_DIR=models/kie/ser
CPU_RE_MODEL_DIR=models/kie/re
CPU_KIE_THREADS=4
CPU_KIE_ENTITY_MIN_CONFIDENCE=0.5
CPU_KIE_MAX_PERSON_CANDIDATES=64
CPU_KIE_MAX_RELATION_CANDIDATES=20000
```

SER cần `model.safetensors`, `config.json`, `tokenizer_config.json`,
`tokenizer.json` và `processor_config.json` (hoặc `preprocessor_config.json`). RE
cần `model.pt` và `config.json` của baseline `source_feature_mlp_64_16`. Runtime
chỉ đọc local, không tải model, không gọi LLM dự phòng. Thiếu hoặc sai model thì
startup báo lỗi. Chế độ SER/RE không yêu cầu file LLM/GGUF và không khởi động
llama-server; các thiết lập llama cũ có thể giữ trong `.env` để chuyển lại.

Sau khi đổi `.env`, dừng supervisor hiện tại bằng Ctrl+C rồi chạy lại:

```bash
.venv-cpu/bin/python -m tools.check
.venv-cpu/bin/python -m tools.run
```

Trên Windows dùng `.venv-cpu\Scripts\python.exe`. Launcher không giết dịch vụ
khác khi cổng đã bận. Muốn chuyển lại LLM chỉ đổi `CPU_EXTRACTION_ENGINE=llm`
rồi restart, giữ nguyên thiết lập llama/student trước đó.

## Luồng SER/RE

OCR được gọi với query nội bộ `include_kie_inputs=true`. Chỉ khi được yêu cầu,
OCR mới encode ảnh PNG chính xác đã dùng nhận dạng, kích thước và token/bbox.
Ảnh được giữ/truyền qua RAM trước khi đóng ảnh đã crop/upscale; không render
hoặc OCR lần nữa để cấp dữ liệu SER. Phần truyền ảnh mới không ghi ảnh tạm.
Các upload PDF tạm của API hiện có vẫn theo cơ chế cũ.

SER chia OCR thành word, nội suy bbox word từ bbox token theo cùng cách export
train, xử lý overflow và kiểm tra không mất word. Khi cần chia subword, chỉ lấy
đại diện word; không đưa metadata overflow vào model. Token/bbox ngoài ảnh hoặc
hash/kích thước ảnh không khớp gây lỗi thay vì âm thầm dùng ảnh khác.

Các số hộ chiếu bằng nhau sau bỏ dấu cách/ký tự phân cách tạo một ứng viên
người; tên chỉ làm anchor bổ sung khi có liên kết cùng hàng duy nhất ở cả hai
phía. Các tên không có bằng chứng đó giữ thành ứng viên riêng. Không ghép tên
gần giống hoặc chọn danh tính bằng điểm confidence. Danh sách này là ứng viên,
có thể chứa người tiền nhiệm hoặc người ký do checkpoint hiện tại chưa có
classifier xác nhận vai trò applicant.

RE chấm các cặp người/trường/entity, giữ mọi LINK được chấp nhận, không chọn một
giá trị thắng theo confidence. Anchor định danh giữ bằng chứng trực tiếp. Vượt
giới hạn số ứng viên/cặp thì báo lỗi, không lặng lẽ cắt bớt. Những số điểm thấp
và các liên kết được chấp nhận xem được trong debug; không coi confidence là
bảo đảm đúng ngữ nghĩa.

Đầu ra dùng các mảng giá trị; alias danh mục được map về cùng mã rồi dedupe.
Danh mục không map được trả `[null]`, giữ literal và cảnh báo ở debug. Ngày số
có thể hiểu cả D/M và M/D giữ hai ngày ISO cùng cảnh báo; thiếu năm hoặc ngày
không hợp lệ không được tự điền. Model hiện chưa có nhãn request type nên
`request_type_code` là `[null]` kèm cảnh báo, không mặc định CAP_MOI.

MRZ dùng luồng hiện có; ở chế độ SER/RE chỉ nhập vào ứng viên đã có số hộ chiếu
khớp duy nhất. Không tự nhập người theo tên/ngày sinh trong chế độ thử này. Khi
chưa có bằng chứng duy nhất, giữ kết quả MRZ thành ứng viên riêng. Nhánh LLM giữ
nguyên quy tắc merge trước đó.

## Debug và giới hạn chất lượng

Debug có `engine`, `engine_debug` (entity, người/anchor, quan hệ, điểm và ngưỡng),
cùng timing `ser_ms`, `person_candidates_ms`, `re_ms`, `mapping_ms`,
`json_build_ms`. Không trả ảnh base64 nội bộ ra hai API client. SER/RE không
sinh token như LLM. `extraction` ở debug SER/RE giữ mảng ứng viên; debug LLM giữ
object compact cũ. API extract giữ cùng schema mảng ở cả hai engine.

Các checkpoint này là **thử nghiệm**: SER còn nhận cả chữ nền thành entity và
RE còn yếu ở người tiền nhiệm/khác trang. Tích hợp API không làm tăng chất lượng
model. Các trường model chưa hỗ trợ không được bịa ra. Không coi readiness là
xác nhận hồ sơ đúng, không dùng output này làm nhãn gold tự động.

## Đồng bộ và dữ liệu riêng

Sửa/test ở repo CPU-only local, commit/push `doc_tai_lieu`, SSH Linux pull
`--ff-only` trong `/home/nab/doc_tai_lieu`, đối chiếu commit, rồi mới restart.
Không sửa source code riêng trên server. `.env`, model, ảnh, PDF, log và kết quả
thử nằm ngoài Git. Chuyển model riêng theo thư mục phía trên và kiểm hash; giữ
backup `.env` trước khi đổi chế độ.
