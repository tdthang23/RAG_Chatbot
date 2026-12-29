# TMU E0 Internship Chatbot — Demo báo cáo thực tập

**Project độc lập chỉ có baseline E0.** Dựa trên mã nguồn `tdthang23/RAG_TMU` (nhánh `main` ngày 08/12/2026) và bản giao diện E0 đã phát triển. Tên package đổi từ `rag_tmu` sang `tmu_e0` để không xung đột với repo luận văn chính.

## Chức năng

- Đọc PDF (native/OCR), Word `.docx`, Excel `.xlsx/.xlsm/.xls`; trích xuất metadata và tạo passage JSONL.
- Hybrid Retrieval: BM25 + BAAI/bge-m3 (embedding local) + Qdrant local + RRF.
- **Chỉ một** LLM sinh câu trả lời: **Qwen3.5-4B `qwen3.5:4b-q4_K_M` qua Ollama Local**.
- Streamlit chatbot: hội thoại, gợi ý câu hỏi, trích dẫn `[Nguồn 1]`, thẻ nguồn có **tiêu đề tài liệu, số hiệu, trang/dòng** và đoạn trích; xem trang PDF gốc khi có file.
- Không chứa Module A applicability, Module B verifier, cấu hình E1/E2/E3 hay các script đánh giá luận văn.

## Sơ đồ

```text
Tài liệu PDF/Word/Excel
      ↓
Ingestion → data/processed/{documents,passages}.jsonl
      ↓
Index (BGE-M3 → Qdrant local, BM25 khởi tạo từ passages)
      ↓
Sinh viên hỏi → BM25 + BGE-M3 + RRF → Top-K passages
      ↓
Qwen3.5-4B Local (Ollama) → Trả lời + ID trích dẫn nội bộ
      ↓
Giao diện hiển thị [Nguồn n] + tiêu đề + trang/dòng + nội dung
```

> **Lưu ý:** E0 chỉ cung cấp câu trả lời dựa trên passage, chưa có module kiểm chứng độc lập. Trích dẫn giúp người đọc đối chiếu, không bảo đảm LLM luôn diễn giải đúng.

## 1. Cài đặt trên Windows / PyCharm

Trong Terminal tại thư mục dự án mới (không chạy trong thư mục `RAG_TMU` cũ):

```powershell
cd D:\CodeCung\TMU_E0_Internship_Chatbot
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all,test]"
python -m pytest tests -q
```

Nếu đã dùng Python phù hợp trong PyCharm, có thể thay `py -3.11` bằng `python`. Tạo venv **mới** để tránh xung đột package `rag_tmu` ở repo cũ.

Cài Ollama từ <https://ollama.com/download/windows> và tải mô hình:

```powershell
ollama pull qwen3.5:4b-q4_K_M
python -m tmu_e0 doctor
```

Nếu đã cài Ollama trên ổ D, đảm bảo CLI nằm trong `PATH` hoặc chạy trực tiếp bằng đường dẫn `ollama.exe` thật. Dịch vụ Ollama vẫn cần chạy tại `http://127.0.0.1:11434`.

Nếu muốn BGE-M3 tải về ổ D, thiết lập trong phiên PowerShell trước khi `index`:

```powershell
$env:HF_HOME = "D:\AI_Model\huggingface"
$env:HF_HUB_CACHE = "D:\AI_Model\huggingface\hub"
```

Có thể đặt các biến này vĩnh viễn trong Windows Environment Variables. Mặc định, Hugging Face dùng cache trong tài khoản Windows.

## 2. Đưa tài liệu vào và tạo index

- Copy văn bản thật, được phép xử lý vào `data/raw/` (có thể tạo thư mục con).
- Nếu cần metadata kiểm duyệt thủ công, copy `data/metadata/registry.example.csv` thành `data/metadata/registry.csv` và điền thông tin. Không bắt buộc để chạy ingestion.
- File `config.yaml` đã có cấu hình OCR. Nếu đường dẫn Tesseract trên Windows khác mặc định, sửa `pdf.tesseract_cmd`; kiểm tra tiếng `vie` và `eng`.

```powershell
python -m tmu_e0 ingest
python -m tmu_e0 index
python -m tmu_e0 doctor
```

**Lần đầu index** sẽ tải BGE-M3 (~GB), nhưng những lần hỏi sau sẽ tái sử dụng embedding cache và Qdrant. Lệnh `index` tạo vector từ corpus (không bắt buộc bật Ollama). Bản CUDA đặt mặc định `retrieval.device: cuda`, dùng RTX 5060 cho BGE-M3 cả khi index và khi mã hoá câu hỏi. Nếu cùng lúc chạy Ollama và bị thiếu VRAM, đổi về `cpu` trong `config.yaml`. Đổi device không làm thay đổi vector index đã tạo trước đó (nếu model/corpus giữ nguyên). Không đưa dữ liệu sinh viên nhạy cảm lên GitHub.

## 3. Chạy chatbot

```powershell
python -m streamlit run main.py
```

Mở <http://localhost:8501>. Hoặc nhấp `start_chat.bat` sau khi đã tạo `.venv` và cài thư viện. Giao diện sử dụng **E0 duy nhất**; không có tùy chọn mô hình khác.

Có thể thử CLI:

```powershell
python -m tmu_e0 ask --question "Điều kiện xét tốt nghiệp là gì?"
```

## 4. Cấu trúc project

```text
TMU_E0_Internship_Chatbot/
├── main.py                 # Streamlit launcher
├── start_chat.bat          # Chạy nhanh trên Windows
├── config.yaml
├── pyproject.toml
├── .streamlit/config.toml
├── data/
│   ├── raw/                # Tài liệu gốc local (gitignored)
│   ├── metadata/           # registry.example.csv
│   ├── processed/          # JSONL (gitignored)
│   └── index/              # Qdrant local (gitignored)
├── src/tmu_e0/
│   ├── ingestion/          # Đọc PDF, Word, Excel; metadata; chunking
│   ├── retrieval.py        # BM25 + BGE-M3 + Qdrant + RRF
│   ├── llm.py              # Chỉ local Qwen Generator
│   ├── engine.py           # Chỉ E0 pipeline
│   ├── evidence.py         # Nguồn tài liệu/title/page/line
│   ├── ui.py               # Giao diện Streamlit
│   ├── io.py               # Config và JSONL
│   ├── cli.py              # ingest/index/ask/report/doctor
│   └── __main__.py
└── tests/                  # Test offline (không tải model)
```

## 5. Hiển thị bằng chứng

- **PDF:** trang/dòng theo thứ tự dòng của text trích xuất/OCR. Vị trí bám theo đúng các Unit góp vào raw_text của chunk; không phải số dòng in trên giấy.
- **Word:** đoạn và dòng hoặc bảng và hàng; không tự suy ra số trang Word.
- **Excel:** sheet và số hàng; không tự suy ra số trang.
- **Tiêu đề tài liệu:** lấy `documents.jsonl` → `metadata.title`; nếu thiếu dùng tên file, **không tự đặt tên tài liệu**.
- Trích dẫn chỉ được gắn khi ID mô hình đưa ra khớp passage đã truy xuất; ID không hợp lệ được hiện `Nguồn chưa xác định`.

## 6. Ghi chú bàn giao

- Project chỉ chứa **mã nguồn**, không chứa file dữ liệu cá nhân, trọng số Qwen, BGE-M3 hay Qdrant index. Copy `data/raw` từ project cũ nếu cần.
- `.venv` và `.git` **không** nằm trong ZIP. Đây là project mới; m có thể `git init -b main` để tạo repo mới riêng.
- Unit tests không kết nối Ollama hoặc tải embedding; để xác nhận chatbot hoàn chỉnh, cần chạy ingest/index và gửi câu hỏi với Ollama thực tế trên máy.
- Nếu có file Word cần hiển thị trang in chính xác thì phải có bước chuyển sang PDF hoặc phân tích bố cục ngoài phạm vi bản E0 này.

## 7. Phiên bản giao diện Dark Mode (Apple-inspired)

**Phiên bản hiện tại là Dark Mode**, lấy cảm hứng từ phong cách tối giản của Apple: nền đen than, chữ trắng, xanh sage dịu và bố cục nhiều khoảng thở.

- Trang bắt đầu: lời giới thiệu lớn và 3 câu hỏi gợi ý có thể nhấn.
- Sidebar: tạo hội thoại mới, đổi qua các hội thoại cũ trong phiên trình duyệt, kiểm tra Ollama và xem trạng thái corpus/index.
- Trang hội thoại: câu hỏi, câu trả lời E0, panel bằng chứng riêng ở desktop; tự xếp một cột trên mobile.
- Nguồn: tiêu đề tài liệu thật, số hiệu/cơ quan nếu có, vị trí **trang/dòng PDF** (hoặc đoạn/bảng Word, sheet/hàng Excel), đoạn trích, xem trang PDF.
- Câu trả lời của LLM được thay các mã passage bằng `[Nguồn n]`, nhưng **không tự tạo nguồn khi ID không khớp**.

Xem thông số giao diện và giới hạn tại `docs/DARK_UI_GUIDE.md`.

### Nâng cấp từ bản E0 sáng

Nên giải nén vào thư mục mới, ví dụ `D:\CodeCung\TMU_E0_Internship_Chatbot_Dark` (không đè `.venv`). Nếu đã có dữ liệu thật, copy `data/raw/`, `data/processed/`, `data/index/` và `data/metadata/registry.csv` từ bản E0 cũ. Giữ nguyên cấu trúc đường dẫn tương ứng; nếu di chuyển corpus, hãy chạy lại `python -m tmu_e0 index` nếu index manifest hoặc Qdrant báo không khớp. Model Ollama và cache Hugging Face ngoài project không cần tải lại nếu còn đúng đường dẫn. Chạy `python -m pip install -e ".[all,test]"` để nâng cấp Streamlit và phụ thuộc UI.

**Lưu ý:** Với giao diện mới, `st.session_state` lưu nhiều hội thoại riêng trong một phiên browser. Không có đăng nhập, không lưu database và không đồng bộ lịch sử giữa các máy.

## 8. BGE-M3 chạy CUDA trên RTX 5060 (bản này đã bật sẵn)

Trong `config.yaml`, `retrieval.device: cuda` đã được thiết lập. Sau khi kích hoạt `.venv`, kiểm tra:

```powershell
python -m tmu_e0 gpu-check
```

Nếu báo `cuda_available: false` hoặc lỗi `sm_120`, hãy cài lại **PyTorch có CUDA 12.8** trong `.venv` (nên dùng Python 3.11/3.12):

```powershell
python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
python -m tmu_e0 gpu-check
```

Tham khảo phiên bản mới tại https://pytorch.org/get-started/locally/ khi cài đặt. Kiểm tra `nvidia-smi` để xác nhận GPU/driver. Không cần cài CUDA Toolkit riêng nếu chỉ sử dụng wheel PyTorch.

Sau khi GPU-check thành công, khởi động lại Streamlit. Không bắt buộc chạy `index` lần nữa chỉ vì thay CPU ↔ CUDA; chạy lại `index` khi corpus hoặc embedding model thay đổi.

Giao diện báo thời gian tổng, **Truy xuất** (BM25 + embedding câu hỏi + Qdrant) và **Qwen** (prompt + sinh trả lời). Lượt đầu tiên cần tải/nạp BGE-M3 và Qwen vào bộ nhớ nên thường lâu hơn.

**RTX 5060 8 GB:** BGE-M3 và Qwen3.5-4B cùng sử dụng GPU có thể hết VRAM. Nếu gặp CUDA out-of-memory: giảm `retrieval.batch_size` về `2` khi index, cân nhắc `llm.num_ctx: 4096`, hoặc trả BGE-M3 về `cpu`. Không nên hứa thời gian suy luận cố định vì còn phụ thuộc Qwen/Ollama.

## 8. Article-level Semantic Chunking (bản 1.3.0)

Project **chỉ parse cấu trúc đến cấp Điều** (và Chương). `1.`, `2.`, `a)` là **dòng danh sách**, không phải `clause`/`point` trong hierarchy. Các Điều ngắn được giữ trọn trong một passage; những Điều dài được chia theo câu, đoạn và danh sách. Danh sách vượt giới hạn được liên kết bằng `semantic_group_id`, cho phép E0 bổ sung các chunk cùng nhóm sau retrieval (có giới hạn).

Thông số chính trong `config.yaml`:

```yaml
chunking:
  parsing_level: article
  max_chars: 1500
  overlap_chars: 120
retrieval:
  expand_semantic_groups: true
  expansion_max_chars: 3500
  expansion_max_passages: 8
```

**Quan trọng sau khi cài bản mới:** Phải đóng Streamlit, chạy lại `python -m tmu_e0 ingest` và `python -m tmu_e0 index` vì passage đã thay đổi. Không dùng lại index cũ. Xem hướng dẫn chi tiết và bài test về hai điều kiện PLO trong [`docs/ARTICLE_CHUNKING.md`](docs/ARTICLE_CHUNKING.md).

Giao diện Dark Mode, GPU/CUDA, Qwen3.5-4B Local và chỉ chế độ E0 không thay đổi. Đây là cải tiến chia chunk, **không phải module kiểm chứng đáp án**.
