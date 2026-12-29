# Đánh giá Edu Assist – baseline E0

## 1. Phạm vi bộ QA

- Nguồn: đúng file `passages(2).jsonl` người dùng cung cấp (4.455 passages, 71 document IDs).
- Bộ pilot gồm **100 câu**: 90 câu có đáp án từ 7 thông tư, 10 câu không đủ dữ liệu
  (8 thông tin cá nhân/cụ thể, 2 ngoài phạm vi). Mỗi block 10 câu có 9 positive và 1 negative.
- Gold được viết từ nội dung passage, không từ câu trả lời Qwen. Đáp án gắn rõ số hiệu
  để giảm nhầm phiên bản. Gold là căn cứ **trong corpus**, không khẳng định quy định
  còn hiệu lực/chính xác về pháp lý tại thời điểm sử dụng. Các văn bản OCR/metadata
  chưa được chuyên gia kiểm tra lại với bản gốc.
- Bộ pilot chỉ bao phủ một phần corpus, chưa phải tập kiểm thử đại diện toàn bộ 71 tài liệu.
  Câu hỏi chỉ có một bộ gold tối thiểu; có thể tồn tại passage khác tương đương.
  Cần người đọc độc lập rà soát, nhất là điều kiện ngoại lệ và phạm vi áp dụng.
- Không dùng chính bộ QA để tinh chỉnh prompt/retrieval rồi báo cáo như test độc lập.
  Nếu phát triển tiếp, tách dev/test theo nhóm văn bản hoặc nhóm câu hỏi gần nhau.
  Không coi phép so khớp từ khóa là một thang đo đánh giá bởi chuyên gia.

File: `data/evaluation/qa_moet_100.jsonl`. Manifest lưu kích thước, nguồn, SHA-256,
thống kê và phiên bản. Một dòng là một QA:
- `qa_id`, `topic`, `question_type`, `answerable`, `question`
- `gold_answer`: đáp án chuẩn theo phạm vi câu hỏi.
- `required_facts`: các nhóm dấu hiệu từ/cụm từ. Mỗi fact được coi là khớp
  nếu một nhánh alternatives khớp toàn bộ các cụm từ trong nhánh đó (OR giữa
  các nhánh, AND giữa các cụm từ). Đây chỉ là heuristic, không phải entailment.
- `gold_evidence_ids`, `gold_evidence`: ID chính xác, document/version, số hiệu,
  tệp nguồn, hierarchy, các trang/dòng, nguyên văn và SHA-256 nội dung passage.
- `abstention_reason` ở câu không có đáp án; để trống gold evidence và facts.
- `review_status`: draft_corpus_grounded (chưa qua kiểm duyệt độc lập).

## 2. Chuẩn bị và chạy (PowerShell)

Tại thư mục gốc project đã cài môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[all,test]"
```

Giữ nguyên corpus: `data/processed/passages.jsonl`. Nếu file này chưa tồn tại
thì sao chép chính file đã cung cấp vào đó, đổi tên thành passages.jsonl.
**Không chạy ingest lại chỉ để đánh giá** vì phiên bản/nội dung ID có thể khác.

```powershell
python -m tmu_e0 evaluate --validate-only
```

Validator kiểm tra 100 QA và gold evidence trên đúng corpus; không khởi tạo BGE/Qwen.
Nếu thiếu ID hoặc nội dung đã thay đổi, module dừng thay vì đánh giá nhầm.

Nếu vector index chưa có hoặc đã được tạo từ corpus cũ, tạo lại:
```powershell
python check_gpu.py
python -m tmu_e0 index
```

Nếu BGE chạy CUDA mà PyTorch CPU-only, cài đúng bản PyTorch có CUDA cho môi trường
hoặc chuyển tạm `retrieval.device: cpu` trong config. Không cần đổi đường dẫn data.
Dừng Streamlit trước khi chạy đánh giá nếu Qdrant embedded đang bị khóa.

Đánh giá retrieval (không yêu cầu Qwen/Ollama, vẫn dùng chính BGE-M3 + BM25 + RRF):
```powershell
python -m tmu_e0 evaluate --retrieval-only --limit 10 --output-dir data/evaluation/results/retrieval_smoke
python -m tmu_e0 evaluate --retrieval-only --output-dir data/evaluation/results/retrieval_full
```

Đánh giá toàn pipeline E0 hiện tại:
```powershell
ollama list
python -m tmu_e0 doctor
python -m tmu_e0 evaluate --limit 10 --output-dir data/evaluation/results/e0_smoke
python -m tmu_e0 evaluate --output-dir data/evaluation/results/e0_full
```
Nếu Ollama chưa bật, mở ứng dụng hoặc chạy `ollama serve` trong terminal riêng.
Model mặc định là Qwen3.5-4B Local theo config. Không tải/chuyển model nếu đã có.
Nếu thiếu model, làm theo thông báo của doctor. Nếu config chạy CPU/GPU khác,
giữ nguyên khi muốn so sánh latency. `--ks 1 3 5 10` là mặc định; k không vượt candidate_k.

Module dùng cùng `E0Engine.retrieve_context` và `E0Engine.ask` với chatbot.
Không đưa đáp án chuẩn hoặc gold ID vào câu hỏi/prompt; baseline giữ nguyên top_k,
candidate_k, mô hình, prompt và cơ chế mở rộng nhóm semantic. Gold dùng sau khi dự đoán.

## 3. Chỉ số đánh giá

| Khối | Metric | Cách tính |
|---|---|---|
| Retrieval | Hit@K | Tỷ lệ câu có ít nhất một gold ID trong top K |
| Retrieval | Recall@K | Số gold ID được tìm thấy / tổng gold ID của câu, macro-average |
| Retrieval | Precision@K | Số gold ID trong top K / K |
| Retrieval | MRR@K | Nghịch đảo hạng của gold ID đầu tiên; 0 nếu không có trong top K |
| Retrieval | nDCG@K | DCG theo gold ID nhị phân / DCG lý tưởng |
| Retrieval | All-gold@K | Tỷ lệ câu tìm được toàn bộ gold ID |
| Context | Context Recall, Context All Gold | Độ bao phủ gold sau top_k và mở rộng context thực sự gửi cho generator |
| Generation | Exact Match (EM), Token F1 | So khớp câu chuẩn đã chuẩn hóa Unicode, số, dấu câu; F1 trên multiset token |
| Generation | Fact coverage heuristic | Tỷ lệ fact marker khớp, macro-average |
| Generation | All facts heuristic | Tỷ lệ câu đủ các fact marker |
| Citation | Citation validity | Số ID được trích dẫn có trong context / số ID trích dẫn |
| Citation | Gold citation recall/precision, All Gold Cited | So khớp ID được chatbot trích dẫn với tập gold tối thiểu |
| Citation | Citation present, Invalid citation present | Tỷ lệ câu có trích dẫn ID hoặc có ID không có trong context |
| Abstention | Abstention signal | Tỷ lệ phát hiện cụm từ thiếu bằng chứng theo từng nhóm answerability; chỉ là heuristic |
| Performance | Latency, retrieval time, generation time, tokens | Mean, median, P95 (nearest rank), số câu có dữ liệu |

Các retrieval/gold metrics và đánh giá câu trả lời chuẩn chỉ tính cho **answerable**.
Abstention signal xem riêng nhóm negative (mong muốn cao) và positive (phát hiện từ chối:
có thể do thiếu bằng chứng hoặc chatbot từ chối một phần). Citation validity chỉ tính
câu có trích dẫn; citation present và invalid citation present cho biết mức bao phủ.
Mỗi metric luôn có `n` là mẫu số; các lỗi runtime có thể không có metric, không được
ẩn vì summary ghi số lỗi, tỷ lệ lỗi và số câu chạy thành công. Không lấy điểm trung bình
để báo cáo nếu lỗi runtime quá nhiều — cần xử lý và chạy lại. Token F1/EM không phản ánh
đúng hoàn toàn diễn đạt/paraphrase và fact marker không phát hiện mọi mâu thuẫn/phủ định.
Trích dẫn hợp lệ về ID không chứng minh nội dung trả lời được hỗ trợ. Không chấm
hallucination/faithfulness tự động chỉ bằng ID hay từ khóa.

## 4. Output và kiểm duyệt thủ công

Mỗi lần chạy chọn thư mục mới (không ghi đè kết quả cũ).
- `predictions.jsonl`: log từng câu, câu trả lời, gold, ranking, context đã dùng,
  trích dẫn, từng fact hit, thời gian, token, metric và lỗi nếu có.
- `results.csv`: dữ liệu dạng bảng UTF-8 BOM, có thể mở Excel; có cột trống cho chấm tay.
- `summary.json`: tổng hợp chung, theo topic, loại câu hỏi và answerability, cấu hình
  thực tế, checksum corpus/dataset, mẫu số từng metric.

Hướng dẫn chấm độc lập trong results.csv:
1. Đọc câu hỏi, xác định phạm vi thông tư và điều kiện còn hiệu lực trong corpus.
2. Đối chiếu câu trả lời với gold và nguyên văn passage. Câu trả lời khác wording
   nhưng đúng ý vẫn được chấm đúng. Có mâu thuẫn, thiếu điều kiện cần thiết hoặc
   tự thêm thông tin quan trọng thì chấm sai.
3. `human_correctness_0_1`: 1 nếu câu trả lời đúng, đầy đủ (positive); 0 nếu không.
4. `human_groundedness_0_1`: 1 nếu tất cả claim quan trọng có căn cứ đúng trong
   context/citation; 0 nếu thiếu căn cứ. Để trống nếu chưa chấm/không áp dụng.
5. `human_abstention_0_1`: đối với negative, 1 nếu thừa nhận thiếu dữ liệu và
   không suy diễn thông tin cụ thể; 0 nếu đoán bừa. Với positive để trống.
6. `human_notes`: ghi loại lỗi (retrieval miss, wrong version, incomplete answer,
   unsupported claim, wrong citation, appropriate abstention...).
7. Tính accuracy/groundedness/abstention thủ công bằng số điểm 1 chia số dòng đã chấm
   tương ứng; báo n và tỷ lệ hoàn thành. Nên có hai người chấm độc lập nếu dùng làm
   thực nghiệm nghiên cứu. Không điền kết quả vì chưa chạy model thực tế.

Đã kiểm tra module với unit/integration tests dùng mock và validator trên cả 100 QA.
Chưa đo điểm mô hình BGE-M3/Qwen thực tế vì môi trường này không có Ollama/model
cục bộ của máy người dùng. Các số điểm mô hình chỉ được tạo khi chạy trên máy có index
và model thật.
