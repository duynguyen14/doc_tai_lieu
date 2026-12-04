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
CPU_SER_MODEL_DIR=models/kie_v2/ser
CPU_RE_MODEL_DIR=models/kie_v2/re
CPU_KIE_THREADS=4
CPU_KIE_RE_BATCH_SIZE=8
CPU_KIE_ENTITY_MIN_CONFIDENCE=0.5
CPU_KIE_MAX_PERSON_CANDIDATES=64
CPU_KIE_MAX_RELATION_CANDIDATES=20000
```

SER cần `model.safetensors`, `config.json`, `tokenizer_config.json`,
`tokenizer.json` và `processor_config.json` (hoặc `preprocessor_config.json`). RE
cần `model.pt` và `config.json`. Hỗ trợ `transformer_layout_re_v2` (v2) và
`source_feature_mlp_64_16` (bản cũ). RE v2 cần thêm `tokenizer/` và
`encoder_config/config.json`; cấu hình encoder phải lấy từ đúng base model đã
train, không suy đoán kích thước từ trọng số. Chuẩn bị từ các file sẵn trên Linux:

```bash
.venv-cpu/bin/python -m tools.prepare_kie_v2 \
  --ser-source /home/nab/tailieu/output/kie_ser_grounded_v2/best_model \
  --re-source /home/nab/tailieu/output/kie_re_transformer_v2 \
  --encoder-config /duong/dan/cache/xlm-roberta-base/config.json \
  --output-dir models/kie_v2
```

Tool kiểm SHA256, không ghi đè artifact khác, không tải model. Thư mục kết quả có
manifest để chuyển riêng, không đưa vào Git. Runtime dựng encoder từ cấu hình
local rồi nạp toàn bộ checkpoint strict; không tải base weights, không gọi LLM
dự phòng. Text pair, marker ANCHOR/ENTITY, mean pooling, geometry scaler, head
và ngưỡng RE giữ đúng hợp đồng train v2. Batch size chỉ thay đổi cách chia lượt
CPU; không đổi ngưỡng sau khi xem test.

Thiếu hoặc sai model thì startup báo lỗi. Chế độ SER/RE không yêu cầu file
LLM/GGUF và không khởi động llama-server; thiết lập llama có thể giữ để đổi lại.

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

SER tạo mention có nguồn, không tự tạo applicant từ mỗi mention tên.
Bước danh tính nhận grid từ đường kẻ trong đúng ảnh OCR (RAM); nếu không có grid
hợp lệ thì xét hàng/khối theo các cột định danh lặp lại. Tên xuống dòng trong cùng
ô được ghép thành entity có danh sách fragment nguồn. Bản ghi cần tên cùng bằng
chứng hộ chiếu/ngày sinh. Tên ở cột quan hệ/chức danh và tên đứng riêng vẫn giữ
trong debug, không tự sinh thêm người. Không có quy tắc riêng cho tên, số hộ
chiếu, quốc gia hay số người của một hồ sơ cụ thể.

Hộ chiếu bằng nhau liên kết các bản ghi có nguồn; tên trùng nhưng hộ chiếu khác
không bị gộp. Record không có passport có thể được hỗ trợ bằng cặp tên/ngày sinh;
không tự ghép các record thiếu passport chỉ bằng tên. Chưa đủ bằng chứng thì giữ
unresolved. Record tên/ngày sinh trùng hoàn toàn trên các trang khác nhau có thể
hợp nhất nếu ngày không mơ hồ và không xung đột hộ chiếu. Hai hàng cùng trang
không bị gộp chỉ vì trùng tên/ngày sinh. Cấu trúc suy ra từ bbox vẫn là giả
thuyết, cần kiểm trên nguồn.

Khi không có record từ cấu trúc, v2 có thể xét cặp hộ chiếu/ngày sinh với tên
bằng chính RE v2. Chỉ một cách hiểu tên duy nhất vượt ngưỡng mới tạo record;
nhiều tên cùng được nhận thì giữ unresolved, không chọn điểm cao nhất. Tên đứng
riêng không có hộ chiếu/ngày sinh vẫn chưa đủ bằng chứng. Với record đã được hỗ
trợ bởi tên/ngày sinh, RE có thể nối hộ chiếu ở xa; cạnh cạnh tranh vẫn bị chặn.

RE chỉ chấm các cặp phù hợp với quyền sở hữu theo hàng/ô. Anchor của record giữ
bằng chứng trực tiếp. Nếu một mention ngoài record được RE nối vào nhiều người,
các cạnh chuyển sang UNRESOLVED thay vì chọn điểm cao nhất hoặc rải vào mọi người.
Thông tin chung toàn nhóm chưa có bằng chứng scope sẽ giữ unresolved. Không có
bộ phân loại ngữ nghĩa xác nhận vai trò applicant, nên record vẫn cần đối chiếu.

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
`identity_re_ms`, `json_build_ms`. Không trả ảnh base64 nội bộ ra hai API client. SER/RE không
sinh token như LLM. `extraction` ở debug SER/RE giữ mảng ứng viên; debug LLM giữ
object compact cũ. API extract giữ cùng schema mảng ở cả hai engine.

Các checkpoint và thuật toán nối mới cần đánh giá end-to-end; điểm train SER/RE
không phải độ chính xác của JSON cuối. Còn giới hạn ở người tiền nhiệm, vai trò,
bảng không kẻ, cấu trúc nhiều cột và liên kết khác trang. Tích hợp API không làm tăng chất lượng
model. Các trường model chưa hỗ trợ không được bịa ra. Không coi readiness là
xác nhận hồ sơ đúng, không dùng output này làm nhãn gold tự động.

## Đồng bộ và dữ liệu riêng

Sửa/test ở repo CPU-only local, commit/push `doc_tai_lieu`, SSH Linux pull
`--ff-only` trong `/home/nab/doc_tai_lieu`, đối chiếu commit, rồi mới restart.
Không sửa source code riêng trên server. `.env`, model, ảnh, PDF, log và kết quả
thử nằm ngoài Git. Chuyển model riêng theo thư mục phía trên và kiểm hash; giữ
backup `.env` trước khi đổi chế độ.

## Danh mục

Giữ nguyên tập mã nguồn đã chốt (quốc tịch 285 mã), chỉ mở rộng alias. Mọi mã
khớp pattern vẫn phải thuộc tập mã; NG999 không được tự chấp nhận. Fuzzy xét điểm
cao nhất và đối thủ của mã khác, kể cả đối thủ dưới ngưỡng nhưng nằm trong khoảng
mơ hồ. Mảng SER/RE giữ các mã ứng viên khi AMBIGUOUS, cùng điểm/alias trong debug;
không chọn một mã thắng. Điểm fuzzy không phải xác suất đúng.

Cơ quan gửi hiện chưa có mã nguồn và model chưa phân loại loại đề nghị: để null
và cảnh báo, không tự đặt mã. Alias không khôi phục được text bị SER gán sai loại.
Dữ liệu thực tế dùng để ghi nhận các giá trị chưa map, không tự động thêm alias
hoặc mã theo dự đoán. Muốn bổ sung alias cần đối chiếu nguồn và tránh alias mơ hồ.
