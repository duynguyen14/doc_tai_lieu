# Danh mục đầu ra CPU

`config/business_catalog.v1.json` nạp hai file cấu hình bên dưới. Chỉnh file rồi
restart dịch vụ để nạp lại; không cần train hay thay trọng số model. Các engine
`llm`, `ser_re`, `ser_pointer` cùng dùng bộ mapping này.

## Loại hộ chiếu

`config/passport_type_rules.v1.json` chứa các quy tắc độc lập với code Python.
Đầu ra `applicants[].passport_type[].value` là chuỗi mã nghiệp vụ:

| Mã | Tên |
| --- | --- |
| `1` | Hộ chiếu ngoại giao |
| `2` | Hộ chiếu công vụ |
| `3` | Hộ chiếu phổ thông |

Giữ **đầy đủ hai ký tự document_code MRZ**, bao gồm `<`. Dùng `issuing_country`
của MRZ, không dùng quốc tịch người mang hộ chiếu. Mã đầy đủ như `POCHN` mang
sẵn thông tin nước cấp; nước cấp truyền riêng mà mâu thuẫn thì không map.

- `PD` → `1`; `PP` → `3`; `PF + VNM` → `2`.
- `PM/PS + KOR` → `3`; `PO + CHN` → `3`, theo quy tắc nghiệp vụ quốc gia đã chốt.
- `PO` với nước cấp khác → `2`.
- `P`, `P<` → `3` là **mặc định nghiệp vụ có thể cấu hình**, không phải bằng
  chứng ICAO rằng mọi giấy tờ có tiền tố này đều là hộ chiếu phổ thông.
- `PS` ngoài KOR có thể là service kiểu cũ hoặc stateless theo cách mã hóa mới.
  Cấu hình hiện dùng ngày cấp trước 2026 cho nhánh service cũ. Không có ngày cấp
  thì giữ cảnh báo `AMBIGUOUS`; giấy tờ đặc biệt ngoài ba nhóm không bị ép thành `3`.
- `PE/PU/PR/PT/PL/PX` không có mã tương ứng trong danh mục 1–3 nên trả `null`
  cùng cảnh báo khi không có bằng chứng khác. Không tự đặt thêm mã `4`.

Quy tắc quốc gia ưu tiên quy tắc chung. Khi thiếu nước cấp, xét các khả năng,
không tự suy ra nước cấp từ quốc tịch. Nếu có nhiều mã hợp lệ, giữ đủ option và
cảnh báo trong grounded/debug. Ngày hết hạn không được dùng để đoán ngày cấp.
Đây là cấu hình phân nhóm nghiệp vụ, không phải công cụ xác minh tính hợp lệ
của mẫu hộ chiếu. Mã thứ hai không có cùng ý nghĩa ở mọi quốc gia/mọi thế hệ.

## Cơ quan ban hành văn bản đề nghị

`config/sender_organizations.v1.json` giữ đủ **224 MA**, tên tiếng Việt `name`,
tên tiếng Anh `name_en` và `aliases` từ danh mục được cung cấp. Không sử dụng
MA_1, MA_2 hay phân loại. File ghi SHA-256 nguồn để đối chiếu.

Chỉ map `note.sender_organization`; `applicants[].passport_issuing_authority`
vẫn là cơ quan cấp hộ chiếu và không dùng danh mục cơ quan gửi công hàm.

Thứ tự: mã chính thức → alias → fuzzy có ngưỡng và khoảng cách ứng viên.
Fuzzy giảm ảnh hưởng các từ chung như “Embassy of the Republic”, xét phần tên
phân biệt, loại cơ quan và địa điểm có trong danh mục. OCR lặp ký tự được xét
với mức phạt, không dùng riêng độ giống của cả câu dài để chọn quốc gia.
`fuzzy.threshold=90`, `min_margin=8` có thể chỉnh trong business catalog.

Các tên tương đương nhưng có nhiều MA (Korea, Chile) và tên thiếu địa điểm
(lãnh sự Nga) giữ tất cả mã ứng viên. Không tự hợp nhất hay đổi MA chính thức.
Không đủ ngưỡng: trả `null`, giữ raw text và quyết định trong debug để bổ sung
alias. Bổ sung alias ở cấu hình thay vì viết điều kiện cho riêng từng hồ sơ.

## API và điểm tin cậy

Cả API thường và `/grounded` trả mã mới, giữ các option, thứ tự nguồn và
`confidence_score` theo cách lấy min điểm model đã có. Điểm fuzzy/rule không
được cộng vào confidence; confidence này không xác nhận mapping chắc chắn.
Đối chiếu `catalog_mapping.entries`, `warnings`, MRZ gốc trong `/debug` khi có
`AMBIGUOUS` hoặc `UNMAPPED`. Bản thường vẫn giữ các mã ứng viên nhưng không có
danh sách cảnh báo như grounded/debug.

`POST /api/v1/ocr/field-extract` nhận thêm hai trường tùy chọn trong JSON hoặc
multipart: `issuing_country` (mã MRZ ba chữ cái), `issue_date` (ISO hoặc DMY).
Mã đầy đủ `POCHN` cũng đọc được trực tiếp. Với passport/sender chưa phân biệt
được, `value=null`, `mapping_status=AMBIGUOUS`, `candidates` chứa các mã để chọn.
