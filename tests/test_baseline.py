"""No model downloads: unit tests for the ONLY baseline engine and hybrid search."""
from types import SimpleNamespace
import json

from tmu_e0.engine import E0Engine
from tmu_e0.retrieval import BM25, HybridRetriever, index_corpus
from tmu_e0.cli import main


class StubRetriever:
    def __init__(self, items=None):
        self.items = items if items is not None else [
            {"passage_id":"P001", "text":"Tốt nghiệp có điều kiện", "source_file":"a.pdf", "source_locator":[{"page":3,"line":2}]},
            {"passage_id":"P002", "text":"Chuẩn đầu ra ngoại ngữ", "source_file":"b.pdf", "source_locator":[{"page":1,"line":6}]},
        ]
        self.calls = []

    def retrieve(self, query, limit):
        self.calls.append((query, limit))
        return self.items[:limit]

class StubLLM:
    def __init__(self):
        self.calls=[]
    def ask_with_evidence(self, question, evidence):
        self.calls.append((question, evidence))
        return SimpleNamespace(text="Điều kiện tốt nghiệp [P001].", model="qwen3.5:4b-q4_K_M", total_tokens=75)


def test_e0_answer_once_without_verifier():
    ret=StubRetriever()
    llm=StubLLM()
    out=E0Engine(ret,llm,top_k=1,candidate_k=2).ask("Điều kiện tốt nghiệp?")
    assert ret.calls == [("Điều kiện tốt nghiệp?",2)]
    assert len(llm.calls)==1
    assert [x["passage_id"] for x in llm.calls[0][1]] == ["P001"]
    assert out["evidence_ids"]==["P001"]
    assert out["sources"][0]["source_locator"][0]=={"page":3,"line":2}
    assert out["tokens"] == 75 and out["latency_sec"] >= 0
    assert "verification" not in out and "mode" not in out


def test_no_evidence_keeps_honest_answer():
    out=E0Engine(StubRetriever([]), StubLLM(),top_k=1,candidate_k=2).ask("Có quy định không?")
    assert out["sources"]==[]


def test_invalid_query_and_limits():
    import pytest
    with pytest.raises(ValueError, match="Câu hỏi"):
        E0Engine(StubRetriever(), StubLLM()).ask("  ")
    with pytest.raises(ValueError, match="top_k"):
        E0Engine(StubRetriever(), StubLLM(),top_k=5,candidate_k=2)


def test_bm25_basic():
    bm = BM25(["học phí học phí", "điều kiện tốt nghiệp"])
    assert bm.search("học phí", 2)[0][0] == 0


class Encoder:
    def encode(self, texts, batch_size=4):
        return [[1.0,0.0] if "học" in s else [0.0,1.0] for s in texts]

class FakeDB:
    def __init__(self):self.ids=[]
    def create(self, vectors, ids):
        self.ids = ids
        assert len(vectors)==len(ids)
    def search(self, vector, limit):return self.ids[:limit]


def test_index_rrf_offline(tmp_path):
    examples=[{"passage_id":"P1","text":"học phí"},{"passage_id":"P2","text":"thời khóa biểu"}]
    file = tmp_path/"passages.jsonl"
    file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in examples), encoding="utf8")
    cfg={"retrieval":{"model":"mock","qdrant_path":str(tmp_path/"index"/"qdrant"),"collection":"test","candidate_k":2,"dense_k":2,"sparse_k":2,"rrf_k":60}}
    db=FakeDB()
    report=index_corpus(examples,cfg,file,encoder=Encoder(),store=db)
    assert report["passages"] == 2
    retriever=HybridRetriever(examples,cfg,encoder=Encoder(),store=db)
    assert [p["passage_id"] for p in retriever.retrieve("học phí")] == ["P1","P2"]


def test_cli_has_no_modes():
    import pytest
    with pytest.raises(SystemExit) as e:
        main(["ask","--mode","E3","--question","test"])
    assert e.value.code == 2
