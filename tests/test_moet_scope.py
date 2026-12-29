"""Regression coverage for the standalone Ministry-only corpus."""
import csv
import json

import pytest
from docx import Document

from tmu_e0.ingestion.metadata import MOET_ISSUER, extract_metadata
from tmu_e0.ingestion.pipeline import build
from tmu_e0.io import config, scoped_passages
from tmu_e0.evidence import build_source_cards, official_source_url
from tmu_e0.ui import CONFIG_PATH


def _doc(path, lines):
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    document.save(path)


def test_header_not_body_mention():
    assert extract_metadata("BỘ GIÁO DỤC VÀ ĐÀO TẠO\nSố: 1/TT-BGDĐT\nĐiều 1. Gửi Trường Đại học Thương mại.")["issuer"] == MOET_ISSUER
    assert extract_metadata("BỘ GIÁO DỤC VÀ ĐÀO TẠO\nTRƯỜNG ĐẠI HỌC THƯƠNG MẠI\nSố: 1/QĐ-TMU")["issuer"] != MOET_ISSUER
    assert extract_metadata("TRƯỜNG ĐẠI HỌC A\nSố: 1/QĐ-A\nCăn cứ văn bản của Bộ Giáo dục và Đào tạo.")["issuer"] != MOET_ISSUER


def test_config_preserves_original_data_paths():
    cfg = config(str(CONFIG_PATH))
    assert cfg["source_scope"] == "moet"
    assert cfg["input_dir"].replace("\\", "/").endswith("/data/raw")
    assert cfg["output_dir"].replace("\\", "/").endswith("/data/processed")
    assert cfg["metadata_registry"].replace("\\", "/").endswith("/data/metadata/registry.csv")
    assert cfg["retrieval"]["qdrant_path"].replace("\\", "/").endswith("/data/index/qdrant")
    assert cfg["retrieval"]["collection"] == "tmu_passages"


def test_moet_pipeline_filters_and_allows_reviewed_scan(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _doc(raw / "ministry.docx", ["BỘ GIÁO DỤC VÀ ĐÀO TẠO", "Số: 1/TT-BGDĐT", "Điều 1. Văn bản minh hoạ dùng cho kiểm thử."])
    _doc(raw / "school.docx", ["BỘ GIÁO DỤC VÀ ĐÀO TẠO", "TRƯỜNG ĐẠI HỌC A", "Số: 2/QĐ-A", "Điều 1. Quy định riêng của trường."])
    _doc(raw / "unknown.docx", ["Điều 1. Văn bản thử không nhận diện cơ quan ban hành."])
    _doc(raw / "unreviewed.docx", ["Điều 1. Chưa được rà soát."])
    registry = tmp_path / "registry.csv"
    with registry.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "issuer", "verification_status", "title", "source_url"])
        writer.writerow(["unknown.docx", MOET_ISSUER, "verified", "Văn bản test", "https://moet.gov.vn/example"])
        writer.writerow(["unreviewed.docx", MOET_ISSUER, "unverified", "", ""])
    cfg = {"input_dir": raw, "output_dir": tmp_path / "output", "metadata_registry": registry, "source_scope": "moet"}
    report = build(cfg)
    assert report["documents_ok"] == 2, report
    assert report["documents_excluded"] == 2
    assert set(report["excluded_files"]) == {"school.docx", "unreviewed.docx"}
    items = scoped_passages(cfg)
    assert {p["source_file"] for p in items} == {"ministry.docx", "unknown.docx"}
    assert all(p["metadata"]["issuer"] == MOET_ISSUER for p in items)
    assert any(p["metadata"]["source_url"] == "https://moet.gov.vn/example" for p in items)
    assert build_source_cards([p for p in items if p["source_file"] == "unknown.docx"], {})[0].source_url == "https://moet.gov.vn/example"


def test_reject_mixed_and_empty_corpus(tmp_path):
    path = tmp_path / "passages.jsonl"
    cfg = {"output_dir": tmp_path, "source_scope": "moet"}
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="chưa có passage"):
        scoped_passages(cfg)
    path.write_text(json.dumps({"passage_id": "bad", "metadata": {"issuer": "Trường A"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="ngoài phạm vi"):
        scoped_passages(cfg)


def test_source_links_are_official():
    assert official_source_url("https://moet.gov.vn/example")
    assert official_source_url("https://vanban.chinhphu.vn/example")
    assert not official_source_url("https://moet.gov.vn.example.org/")
    assert not official_source_url("javascript:alert(1)")
