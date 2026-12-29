# Article-level Structure Parsing + Semantic Chunking (E0)

## Mục tiêu

Duy trì toàn bộ nội dung của **một Điều ngắn** trong cùng passage, đặc biệt các khối chứa **câu dẫn + danh sách điều kiện**, mà không phân tích Khoản (`1.`, `2.`) hay Điểm (`a)`, `b)`) thành hierarchy pháp lý riêng.

Đây là bản thay đổi chunking cho **baseline E0**, không có Module A, Module B hay E1–E3.

## Cơ chế

1. Đọc PDF/Word/Excel thành các Unit, mỗi Unit giữ locator theo nguồn. Đối với PDF, locator gồm trang và số thứ tự dòng của text trích xuất hoặc OCR; đối với Word/Excel, dùng vị trí tương ứng.
2. Nhận diện `Chương` và `Điều`; chỉ ghi `chapter`, `article`, `article_title`. Các trường `clause` và `point` được duy trì ở giá trị `null` để tương thích ngược với schema cũ, **không được parse**.
3. Nếu tổng nội dung Điều (hoặc phân đoạn văn bản ngoài Điều) **≤ `max_chars`**, giữ nguyên thành một chunk, kể cả khi có `1.`, `2.` hoặc `a)`, `b)`.
4. Nếu Điều dài hơn `max_chars`, phân đoạn theo câu/đoạn và nhận diện nhóm liệt kê **như định dạng văn bản**, không biến nhóm thành Khoản/Điểm pháp lý. Khối danh sách được ưu tiên giữ cùng câu dẫn khi còn vừa ngân sách.
5. Với danh sách vượt ngân sách, chia tại ranh giới mục liệt kê (khi có thể), giữ một `semantic_group_id` chung cho các phần. Nếu câu dẫn đủ ngắn, lặp lại nguyên văn và locator của nó trong từng phần; nếu quá dài, giữ ở một phần riêng nhưng vẫn liên kết nhóm.
6. Sau Hybrid Retrieval, `expand_evidence()` bổ sung các chunk lân cận **thuộc cùng `semantic_group_id`** nếu còn trong `expansion_max_chars` và `expansion_max_passages`. Không cần gọi embedding lần thứ hai.
7. Mỗi đoạn có `article_id` để truy vết Điều; `source_locator` chỉ chứa những Unit thực sự được đưa vào `raw_text` của chunk đó. Độ dài của `text` có thể lớn hơn `max_chars` vì có thêm nhãn Chương/Điều giúp truy xuất.

## Ví dụ: Điều 4 về chuẩn đầu ra

Văn bản đầu vào (trích lược để minh họa):

> Điều 4. Đánh giá mức độ đạt chuẩn đầu ra của CTĐT
> 
> Sinh viên đạt chuẩn đầu ra khi thỏa mãn đồng thời hai điều kiện:
> 
> 1. Đạt PLO ngoại ngữ và PLO tin học.
> 2. Các PLO còn lại từ 5,0 điểm hoặc điểm trung bình đánh giá các PLO từ 5,0 điểm.

Với `max_chars: 1500`, ví dụ trên nằm trong **một passage**, nhờ đó LLM thấy được cả từ "đồng thời" và hai điều kiện, không phải suy đoán từ những mảnh rời rạc.

## Cấu hình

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

`overlap_chars` chỉ được sử dụng ở nhánh chia **một dòng nguồn quá dài**, không phải cách ghép các điều kiện. Tăng `max_chars` sẽ tăng độ dài đoạn mã hóa và prompt; cần cân nhắc context VRAM khi chạy Qwen3.5-4B.

## Đã có corpus/index cũ thì phải làm gì?

**Bắt buộc tạo lại cả corpus lẫn vector index**, vì ranh giới chunk và passage ID đã thay đổi:

```powershell
# Đóng Streamlit (Ctrl+C) để tránh giữ khóa Qdrant embedded
python -m tmu_e0 ingest
python -m tmu_e0 index
python -m streamlit run main.py
```

Nếu đang ở phiên bản cũ và chỉ muốn cập nhật source code, dùng bản PATCH. Không chép đè các file dữ liệu thật từ project cũ. Sau khi tạo index, nhấn “Tải lại corpus và index” trong sidebar hoặc khởi động lại Streamlit.

## Kiểm tra nhanh một Điều

```powershell
@'
import json
from pathlib import Path
path = Path("data/processed/passages.jsonl")
for line in path.open(encoding="utf-8"):
    p = json.loads(line)
    if p.get("hierarchy", {}).get("article") == "4":
        print("\n", p["passage_id"], "article_id=", p.get("article_id"))
        print("group=", p.get("semantic_group_id"))
        print("locators=", p.get("source_locator"))
        print(p["raw_text"][:2000])
'@ | python -
```

> **Chú ý:** Câu trả lời có đầy đủ các điều kiện còn phụ thuộc vào chất lượng trích xuất OCR, khả năng retrieval chọn đúng Điều và khả năng Qwen sinh nội dung. Cách này cải thiện chunking, không bảo đảm LLM không sai. Dải dòng là dòng của văn bản đã trích xuất, không phải line number in trên PDF.

## Hạn chế

- Ranh giới đoạn/danh sách được phát hiện bằng quy tắc regex và dấu câu; OCR sai số thứ tự danh sách hoặc ngắt dòng bất thường có thể làm nhóm sai.
- Nếu một danh sách dài vượt ngân sách expansion, Qwen vẫn có thể không nhận đủ các mục; có thể tăng các giới hạn hoặc đánh giá trên QA thực tế.
- Article-level mang nhiều ngữ cảnh nhưng có thể giảm độ chính xác với câu hỏi rất chi tiết; đo Evidence Recall@K và Answer Correctness trước/sau trên cùng bộ QA để kiểm chứng.
- Nếu một DOCX chứa bảng, các Unit bảng được tách riêng để bảo toàn định dạng và locator.
