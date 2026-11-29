# Document Extraction CPU

Project inference độc lập, chỉ chạy CPU trên Linux/Windows x64. Không cần DB,
CUDA, vLLM, dataset train hay repository cha khi triển khai. Có thể copy nguyên
thư mục này sang repository Git riêng. Model và bộ wheel không đưa lên Git.

Luồng giữ cùng prompt short-key v8, tokenizer, reconstruction, MRZ parser,
catalog alias/fuzzy và JSON mảng của production:


