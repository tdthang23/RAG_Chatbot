"""Regression tests for Article-only parsing and semantic-list preservation."""
from pathlib import Path
import json
from types import SimpleNamespace

from tmu_e0.ingestion.structure import passages_from_units
from tmu_e0.ingestion.types import Unit
from tmu_e0.engine import E0Engine
from tmu_e0.retrieval import HybridRetriever


def units(lines, *, page=2, method="native"):
    return [Unit(x, {"page": page, "line": n}, method) for n, x in enumerate(lines, start=1)]


CASE = [
    "Điều 4. Đánh giá mức độ đạt chuẩn đầu ra của CTĐT",
    "Sinh viên đạt được chuẩn đầu ra của chương trình đào tạo khi thỏa mãn đồng thời",
    "2 điều kiện sau:",
    "1. Đạt PLO ngoại ngữ và PLO tin học;",
    "2. Các PLOs còn lại có điểm đạt (PLOs ≥ 5,0 điểm theo thang điểm 10) hoặc",
    "trung bình cộng điểm đánh giá các PLOs ≥ 5,0 điểm (theo thang điểm 10).",
]


def test_full_short_article_preserves_both_requirements_and_operators():
    chunks = passages_from_units(units(CASE), max_chars=500, overlap_chars=50)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["hierarchy"]["article"] == "4"
    assert chunk["hierarchy"]["clause"] is None
    assert chunk["hierarchy"]["point"] is None
    assert chunk["article_seq"] == 1
    assert "đồng thời" in chunk["raw_text"]
    assert "1. Đạt PLO ngoại ngữ và PLO tin học" in chunk["raw_text"]
    assert "2. Các PLOs còn lại" in chunk["raw_text"]
    assert "hoặc" in chunk["raw_text"]
    assert len(chunk["locators"]) == len(CASE)
    assert chunk["semantic_group_id"] is None


def test_long_list_is_linked_and_locators_are_exact():
    chunks = passages_from_units(units(CASE), max_chars=180, overlap_chars=20)
    assert len(chunks) >= 3
    groups = {c["semantic_group_id"] for c in chunks}
    assert len(groups) == 1 and None not in groups
    assert len({c["article_seq"] for c in chunks}) == 1
    assert any("1. Đạt PLO" in c["raw_text"] for c in chunks)
    assert any("2. Các PLOs" in c["raw_text"] for c in chunks)
    for c in chunks:
        assert all(CASE[loc["line"] - 1] in c["raw_text"] for loc in c["locators"])
        assert len(c["raw_text"]) <= 180


def test_article_separation_and_no_clause_point_parse():
    rows = units([
        "Chương I. ĐÀO TẠO",
        "Điều 3. Học bổng",
        "1. Tiêu chí A.",
        "2. Tiêu chí B.",
        "Điều 4. Chuẩn đầu ra",
        "a) Ngoại ngữ.",
        "b) Tin học.",
    ])
    chunks = passages_from_units(rows, 500, 20)
    assert len(chunks) == 3  # chapter header + article 3 + article 4
    assert [c["hierarchy"]["article"] for c in chunks] == [None, "3", "4"]
    assert all(c["hierarchy"]["clause"] is None for c in chunks)
    assert all(c["hierarchy"]["point"] is None for c in chunks)
    assert chunks[1]["article_seq"] != chunks[2]["article_seq"]
    assert "a) Ngoại ngữ" in chunks[2]["raw_text"]
    assert "b) Tin học" in chunks[2]["raw_text"]


def test_pdf_cross_page_list_stays_together_with_real_pages():
    text = CASE.copy()
    source = [Unit(line, {"page": 2 if i <= 3 else 3, "line": i if i <= 3 else i - 3}, "native")
              for i, line in enumerate(text, 1)]
    chunks = passages_from_units(source, 500, 30)
    article = chunks[0]
    assert {(d["page"], d["line"]) for d in article["locators"]} == {
        (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)
    }


def test_long_prose_respects_source_line_boundaries():
    text = ["Điều 8. Một điều dài"] + [f"Đây là quy định thuộc dòng {i} với nội dung minh họa khá dài." for i in range(1, 13)]
    chunks = passages_from_units(units(text), max_chars=200, overlap_chars=20)
    assert len(chunks) >= 3
    assert all(c["hierarchy"]["article"] == "8" for c in chunks)
    assert all(c["article_seq"] == 1 for c in chunks)
    # The old implementation incorrectly gave every fragment all 13 source lines.
    assert all(len(c["locators"]) < len(text) for c in chunks)
    assert all(text[loc["line"] - 1] in c["raw_text"] for c in chunks for loc in c["locators"])
    assert all(len(c["raw_text"]) <= 200 for c in chunks)


def test_oversized_single_ocr_line_uses_its_only_true_locator():
    line = "Điều 9. Nội dung dài. " + "Điều kiện được xem xét nếu đạt tiêu chuẩn. " * 35
    chunks = passages_from_units([Unit(line, {"page": 5, "line": 7}, "ocr")], 160, 20)
    assert len(chunks) > 3
    assert all(c["locators"] == [{"page": 5, "line": 7}] for c in chunks)
    assert all(len(c["raw_text"]) <= 160 for c in chunks)


def test_excel_rows_still_individual_no_article_parse():
    items = [Unit("Mã: 001; Họ tên: A", {"sheet": "K60", "row": 25}, "excel"),
             Unit("Mã: 002; Họ tên: B", {"sheet": "K60", "row": 26}, "excel")]
    chunks = passages_from_units(items, 500, 20)
    assert len(chunks) == 2
    assert [p["locators"][0]["row"] for p in chunks] == [25, 26]
    assert all(c["article_seq"] is None for c in chunks)


class _Encoder:
    def encode(self, texts, batch_size=4):
        return [[1.0, 0.0] for _ in texts]


class _Store:
    def search(self, vector, limit):
        return []


class _Model:
    def __init__(self):
        self.evidence = []

    def ask_with_evidence(self, question, evidence):
        self.evidence = evidence
        return SimpleNamespace(text="Đã trả lời bằng nguồn.", total_tokens=25, model="mock")


def test_long_list_sibling_expansion_reaches_generator():
    chunks = passages_from_units(units(CASE), 180, 20)
    passages = [
        {"passage_id": f"P{i}", "document_id": "DOC_demo", "text": c["text"],
         "raw_text": c["raw_text"], "semantic_group_id": f"DOC_demo_{c['semantic_group_id']}",
         "source_file": "demo.pdf", "source_locator": c["locators"]}
        for i, c in enumerate(chunks, 1)
    ]
    cfg = {"retrieval": {"model": "mock", "qdrant_path": "ignored", "collection": "mock",
                         "top_k": 1, "candidate_k": 3,
                         "expand_semantic_groups": True,
                         "expansion_max_chars": 1000, "expansion_max_passages": 8}}
    retriever = HybridRetriever(passages, cfg, encoder=_Encoder(), store=_Store())
    model = _Model()
    # Mimic retrieval returning only the short introductory chunk.
    retriever.retrieve = lambda _q, _k: [passages[0]]
    result = E0Engine(retriever, model, top_k=1, candidate_k=3).ask("Chuẩn đầu ra là gì?")
    text = "\n".join(p["raw_text"] for p in model.evidence)
    assert "1. Đạt PLO" in text and "2. Các PLOs" in text
    assert len(result["evidence_ids"]) == len(model.evidence)
    assert len(model.evidence) > 1


def test_sibling_expansion_can_be_disabled():
    examples = [
        {"passage_id": "A", "semantic_group_id": "G", "text": "Nội dung 1"},
        {"passage_id": "B", "semantic_group_id": "G", "text": "Nội dung 2"},
    ]
    ret = HybridRetriever(examples, {"retrieval":{"model":"mock", "qdrant_path":"ignored",
                                 "collection":"mock", "expand_semantic_groups":False}},
                          encoder=_Encoder(), store=_Store())
    assert [x["passage_id"] for x in ret.expand_evidence([examples[0]])] == ["A"]


def test_sibling_expansion_respects_budget():
    examples = [
        {"passage_id":"A", "semantic_group_id":"G", "text":"a" * 100},
        {"passage_id":"B", "semantic_group_id":"G", "text":"b" * 100},
        {"passage_id":"C", "semantic_group_id":"G", "text":"c" * 100},
    ]
    ret = HybridRetriever(examples, {"retrieval":{"model":"mock", "qdrant_path":"ignored",
                                 "collection":"mock", "expand_semantic_groups":True,
                                 "expansion_max_chars":110,"expansion_max_passages":3}},
                          encoder=_Encoder(), store=_Store())
    assert [x["passage_id"] for x in ret.expand_evidence([examples[0]])] == ["A", "B"]


def test_docx_pipeline_populates_article_and_list_metadata(tmp_path):
    from docx import Document
    from tmu_e0.ingestion.pipeline import build
    raw = tmp_path / "raw"
    out = tmp_path / "processed"
    raw.mkdir()
    document = Document()
    for line in CASE:
        document.add_paragraph(line)
    document.add_paragraph("Điều 5. Một nội dung khác")
    document.add_paragraph("Đây là nội dung độc lập.")
    document.save(raw / "chuandaura.docx")
    cfg = {"input_dir": raw, "output_dir": out, "metadata_registry": tmp_path / "missing.csv",
           "chunking": {"parsing_level": "article", "max_chars": 500, "overlap_chars": 30},
           "quality": {"min_passage_chars": 4}}
    report = build(cfg)
    assert report["documents_failed"] == 0, report
    passages = [json.loads(line) for line in (out / "passages.jsonl").read_text(encoding="utf-8").splitlines()]
    p4 = [p for p in passages if p["hierarchy"]["article"] == "4"]
    p5 = [p for p in passages if p["hierarchy"]["article"] == "5"]
    assert len(p4) == 1
    assert "2. Các PLOs" in p4[0]["raw_text"]
    assert p4[0]["article_id"] != p5[0]["article_id"]
    assert p4[0]["semantic_group_id"] is None
    assert len(p4[0]["source_locator"]) == len(CASE)
    assert p4[0]["hierarchy"]["clause"] is None
