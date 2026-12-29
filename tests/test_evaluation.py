from pathlib import Path
import hashlib
import json
import pytest
from types import SimpleNamespace

from tmu_e0.evaluation import (
    load_dataset, ranked_scores, score_prediction, summarize, exact_match,
    token_f1, fact_hits, abstention_signal, evaluate,
)


def fixture_qa(tmp_path):
    raw = "Tối thiểu 15,00 điểm."
    p = {"passage_id": "DOC_a_P00001", "document_id": "DOC_a", "version_id": "VER_a",
         "raw_text": raw, "text": raw, "source_file": "a.pdf",
         "metadata": {"document_number": "01/2026/TT-BGDĐT"}}
    ev = {**p, "document_number": p["metadata"]["document_number"], "quote": raw,
          "raw_text_sha256": hashlib.sha256(raw.encode()).hexdigest()}
    qa = {"qa_id": "Q1","topic": "Tuyển sinh", "question_type": "factoid", "answerable": True,
          "question": "Ngưỡng bao nhiêu?", "gold_answer": "15 điểm",
          "gold_evidence_ids": [p["passage_id"]], "gold_evidence": [ev],
          "required_facts": [{"fact_id": "F01", "alternatives": [["15 điểm"]]}]}
    negative = {"qa_id": "Q2", "topic": "Ngoài phạm vi", "question_type": "missing_specific",
                "answerable": False, "question": "Điểm của cá nhân tôi là bao nhiêu?",
                "gold_answer": "Không đủ bằng chứng", "gold_evidence_ids": [], "gold_evidence": [],
                "required_facts": [], "abstention_reason": "Cần điểm cá nhân."}
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [qa, negative]), encoding="utf-8")
    (tmp_path / "passages.jsonl").write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
    return dataset, p, qa, negative


def test_ranked_metrics_multiple_gold():
    m = ranked_scores(["a", "x", "b"], ["a", "b"], [1, 2, 3])
    assert m["recall@1"] == 0.5
    assert m["hit@1"] == 1
    assert m["precision@2"] == 0.5
    assert m["mrr@3"] == 1
    assert m["all_gold@2"] == 0
    assert m["all_gold@3"] == 1
    assert 0 < m["ndcg@3"] < 1
    assert ranked_scores(["a"], [], [1]) == {}


def test_text_scoring():
    assert exact_match("15,00 điểm [DOC_a_P00001]", "15 điểm") == 1
    assert token_f1("một hai ba", "một hai") == 0.8
    assert fact_hits("15,00 điểm", [{"alternatives": [["15 điểm"]]}]) == [True]
    assert fact_hits("115 điểm", [{"alternatives": [["15 điểm"]]}]) == [False]


def test_citations_and_negatives(tmp_path):
    _, _, qa, neg = fixture_qa(tmp_path)
    pred = {"answer": "15 điểm [DOC_a_P00001] [DOC_bad_P00001]",
            "ranked_candidate_ids": ["other", "DOC_a_P00001"], "evidence_ids": ["DOC_a_P00001"]}
    m = score_prediction(qa, pred, [1, 2])
    assert m["recall@1"] == 0
    assert m["context_recall"] == 1
    assert m["gold_citation_recall"] == 1
    assert m["citation_validity"] == 0.5
    assert m["invalid_citation_present"] == 1
    assert m["all_facts_heuristic"] == 1
    assert "token_f1" not in score_prediction(neg, pred, [1])
    assert abstention_signal("Chưa có đủ bằng chứng để trả lời.") == 1
    assert abstention_signal("Điểm của bạn là 9.") == 0


def test_validate_wrong_corpus(tmp_path):
    path, p, _, _ = fixture_qa(tmp_path)
    assert len(load_dataset(path, [p])) == 2
    with pytest.raises(ValueError, match="nội dung passage"):
        load_dataset(path, [{**p, "raw_text": "Đã sửa"}])


def test_failed_denominator():
    s = summarize([{"status": "ok", "answerable": True, "metrics": {"recall@1": 0.5}},
                   {"status": "error", "answerable": False, "metrics": {}}])
    assert s["error_rate"] == 0.5
    assert s["metrics"]["recall@1"] == {"mean": 0.5, "n": 1}


@pytest.mark.parametrize("retrieval_only", [False, True])
def test_evaluate_integration(tmp_path, monkeypatch, retrieval_only):
    path, p, _, _ = fixture_qa(tmp_path)
    import tmu_e0.retrieval as retrieval
    import tmu_e0.llm as llm
    class MockRetriever:
        def __init__(self, corpus, cfg): pass
        def retrieve(self, query, limit): return [p]
        def expand_evidence(self, selected): return selected
        def close(self): pass
    class MockLLM:
        model = "mock"
        def __init__(self, **kwargs): pass
        def check_connection(self): return {"installed": True}
        def ask_with_evidence(self, question, passages):
            return SimpleNamespace(text="15 điểm [DOC_a_P00001]" if "Ngưỡng" in question else
                                   "Không đủ bằng chứng", model="mock", total_tokens=12)
        def close(self): pass
    monkeypatch.setattr(retrieval, "HybridRetriever", MockRetriever)
    monkeypatch.setattr(llm, "QwenLocalClient", MockLLM)
    cfg = {"output_dir": str(tmp_path), "retrieval": {"top_k": 1, "candidate_k": 2}, "llm": {}}
    out = tmp_path / "run"
    assert evaluate(cfg, dataset=path, output_dir=out, ks=[1, 2], retrieval_only=retrieval_only) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["overall"]["successful"] == 2
    assert s["overall"]["metrics"]["recall@1"]["mean"] == 1
    assert "token_f1" in s["overall"]["metrics"] if not retrieval_only else "token_f1" not in s["overall"]["metrics"]
    assert (out / "results.csv").exists()
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 2
