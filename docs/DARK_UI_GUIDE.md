# Giao diện Edu Assist — Dark Mode (E0)

Giao diện Dark Mode hỗ trợ sinh viên tra cứu văn bản Bộ GD&ĐT, không gắn với một trường cụ thể.

## Thiết kế

- Nền chính: `#101114`; sidebar: `#17191D`; thẻ tài liệu `#232529`.
- Điểm nhấn xanh dương dịu `#A9CCFF` cho nút, nhãn nguồn và trạng thái.
- Bố cục desktop: Sidebar lịch sử | Hội thoại | Panel bằng chứng.
- Bố cục mobile: Dồn hội thoại và nguồn theo một cột; sidebar tự thu gọn theo Streamlit.
- Màn hình chào: câu giới thiệu lớn + 3 câu hỏi gợi ý có thể nhấn.
- Màn hình hội thoại: nhiều phiên chat độc lập trong **cùng phiên trình duyệt**, trích dẫn `[Nguồn n]`, đo thời gian/tokens.
- Panel bằng chứng: tiêu đề thật từ `documents.jsonl`, số hiệu (nếu có), số trang/dòng của PDF hoặc vị trí tương ứng trong Word/Excel. Có thể mở nội dung passage và trang PDF gốc.

## Tệp được thay đổi

- `.streamlit/config.toml`: theme tối.
- `assets/dark.css`: giao diện và responsive CSS.
- Biểu tượng mũ tốt nghiệp 🎓 thay logo T của phiên bản TMU.
- `src/tmu_e0/ui.py`: trải nghiệm chat, lịch sử phiên, gợi ý, thẻ bằng chứng.
- `tests/test_dark_ui.py`: test offline cho trạng thái hội thoại và assets.
- `pyproject.toml`: Streamlit tối thiểu phiên bản 1.48.

## Chạy

```powershell
cd D:\CodeCung\RAG_Chatbot
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[all,test]"
python -m pytest tests -q
python -m streamlit run main.py
```

Nếu chưa có dữ liệu/index:

```powershell
python -m tmu_e0 ingest
python -m tmu_e0 index
python -m tmu_e0 doctor
```

Tài liệu gốc do Bộ GD&ĐT ban hành nằm ở `data/raw/`; xem README để rà soát các tệp bị loại. Các mô hình vẫn được tải/cài ngoài file ZIP.

## Giới hạn cần trình bày đúng trong báo cáo

- **E0**: BM25 + BGE-M3 + RRF + Qdrant + Qwen3.5-4B Local; không có E1–E3, Module A/B hoặc bước kiểm chứng đáp án.
- Bằng chứng là các passage được truy xuất; câu trả lời của LLM có thể diễn giải chưa đúng. Trích dẫn mã không hợp lệ bị cảnh báo.
- Chỉ số dòng PDF tương ứng kết quả trích xuất/OCR, không nhất thiết là dòng in vật lý trên trang. Word và Excel không có trang PDF mặc định.
- Lịch sử hội thoại chỉ nằm trong `st.session_state`: không đồng bộ tài khoản và không lưu xuống database.
- Bản này được xác minh bằng unit tests offline, chưa benchmark thực tế trên RTX 5060/Ollama; UI cần được mở trên máy có Streamlit và dữ liệu thực để nghiệm thu cuối.
