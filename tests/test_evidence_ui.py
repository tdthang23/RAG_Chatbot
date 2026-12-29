"""Offline tests: proof that the UI presents real, human-readable source locations."""
import json
from pathlib import Path

from tmu_e0.evidence import (
    build_source_cards, display_answer, format_location, load_documents, safe_source_path,
)


def test_pdf_page_line_ranges_and_two_pages():
    loc = [
        {"page": 2, "line": 7}, {"page": 2, "line": 8},
        {"page": 2, "line": 10}, {"page": 3, "line": 1},
        {"page": 2, "line": 8},
    ]
    assert format_location({"source_locator": loc}) == ("Trang 2, dòng 7–8, 10; Trang 3, dòng 1", 2)


def test_word_and_excel_positions_are_not_fabricated_pages():
    assert format_location({"source_locator": [{"paragraph": 4, "line": 1}, {"paragraph": 4, "line": 2}]}) == ("Đoạn 4, dòng 1–2", None)
    assert format_location({"source_locator": [{"table": 3, "row": 2}]}) == ("Bảng 3, hàng 2", None)
    assert format_location({"source_locator": [{"sheet": "K60", "row": 15}]}) == ('Sheet “K60”, hàng 15', None)
    assert format_location({"source_locator": []}) == ("Chưa có thông tin vị trí", None)


def test_metadata_join_and_title_fallback(tmp_path):
    file = tmp_path / "documents.jsonl"
    file.write_text(json.dumps({
        "document_id": "D1", "source_file": "quyetdinh.pdf",
        "metadata": {"title": "Quyết định về học bổng", "document_number": "123/QĐ-TMU", "issuer": "Trường Đại học Thương mại"},
    }, ensure_ascii=False) + "\n", encoding="utf8")
    docs = load_documents(file)
    passages = [
        {"document_id": "D1", "passage_id": "DOC_123_P00001", "source_file": "quyetdinh.pdf",
         "raw_text": "Khoản 1: ...", "source_locator": [{"page": 4, "line": 13}, {"page": 4, "line": 14}]},
        {"document_id": "D2", "passage_id": "DOC_456_P00002", "source_file": "excel/bang_hoc_bong.xls",
         "raw_text": "Hàng mẫu", "source_locator": [{"sheet": "Học bổng", "row": 18}]},
    ]
    cards = build_source_cards(passages, docs)
    assert cards[0].title == "Quyết định về học bổng"
    assert cards[0].document_number == "123/QĐ-TMU"
    assert cards[0].location == "Trang 4, dòng 13–14"
    assert cards[1].title == "bang_hoc_bong.xls"
    assert cards[1].location == 'Sheet “Học bổng”, hàng 18'


def test_citation_display_never_shows_internal_id():
    cards = build_source_cards([
        {"document_id": "a", "passage_id": "DOC_abcd_P00001", "source_file": "van_ban.pdf", "raw_text": "A", "source_locator": [{"page": 1, "line": 4}]},
        {"document_id": "b", "passage_id": "DOC_efgh_P00002", "source_file": "van_ban2.pdf", "raw_text": "B", "source_locator": [{"page": 2, "line": 5}]},
    ], {})
    answer, used, missing = display_answer("Được áp dụng. [DOC_abcd_P00001] và [PASSAGE DOC_efgh_P00002].", cards)
    assert "Nguồn 1" in answer and "Nguồn 2" in answer
    assert "DOC_" not in answer
    assert used == (1, 2) and missing == 0


def test_unknown_citation_is_not_claimed_as_valid():
    shown, used, missing = display_answer("Quy định A [DOC_abcdef_P99999].", [])
    assert "Nguồn chưa xác định" in shown
    assert used == () and missing == 1


def test_safe_source_path_rejects_traversal(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    (root / "doc.pdf").write_bytes(b"%PDF")
    (tmp_path / "secret.pdf").write_bytes(b"%PDF")
    assert safe_source_path(root, "doc.pdf") == root / "doc.pdf"
    assert safe_source_path(root, "../secret.pdf") is None
    assert safe_source_path(root, r"..\secret.pdf") is None
    assert safe_source_path(root, "missing.pdf") is None


def test_unknown_unbracketed_id_not_exposed():
    shown, used, missing = display_answer("Xem DOC_abcdef_P99999.", [])
    assert "DOC_" not in shown and "Nguồn chưa xác định" in shown
    assert used == () and missing == 1
