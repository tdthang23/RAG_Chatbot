"""Tests for the local Ollama generator, no verifier and no real HTTP calls."""
import requests
import pytest
from tmu_e0.llm import QwenLocalClient, format_evidence


class Response:
    def __init__(self, data, status=200):
        self.data=data
        self.status_code=status
        self.text="not found"
    def raise_for_status(self):
        if self.status_code>=400:
            raise requests.exceptions.HTTPError(response=self)
    def json(self):return self.data

class Session:
    def __init__(self, msg="Câu trả lời [P001]", models=None):
        self.calls=[]
        self.msg=msg
        self.models=models or ["qwen3.5:4b-q4_K_M"]
    def post(self,url,*,json,timeout):
        self.calls.append(("POST",url,json))
        return Response({"message":{"content":self.msg},"model":"qwen3.5:4b-q4_K_M", "eval_count":18, "prompt_eval_count":34, "done_reason":"stop"})
    def get(self,url,*,timeout):
        self.calls.append(("GET",url,None))
        return Response({"models":[{"name":m} for m in self.models]})


def example():
    return [{"passage_id":"P001", "source_file":"vanban.pdf", "source_locator":[{"page":3,"line":5}],"text":"Quyết định có hiệu lực từ ngày ký."}]


def test_local_generator_no_cloud_or_verifier(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST",raising=False)
    monkeypatch.delenv("OLLAMA_MODEL",raising=False)
    ses=Session()
    client=QwenLocalClient(session=ses)
    result=client.ask_with_evidence("Hiệu lực khi nào?",example())
    assert result.total_tokens==52 and result.model=="qwen3.5:4b-q4_K_M"
    assert "P001" in format_evidence(example())
    method,url,payload=ses.calls[0]
    assert (method,url)==("POST","http://127.0.0.1:11434/api/chat")
    assert payload["model"]=="qwen3.5:4b-q4_K_M"
    assert payload["think"] is False and payload["stream"] is False
    assert "format" not in payload
    assert "Bộ Giáo dục và Đào tạo" in payload["messages"][0]["content"]
    assert "quy định riêng của một trường" in payload["messages"][0]["content"]
    assert not hasattr(client,"verify_claim") and not hasattr(client,"verify_answer")


def test_no_evidence_skips_model():
    session=Session()
    result=QwenLocalClient(session=session).ask_with_evidence("Hiệu lực?",[])
    assert result.finish_reason=="no_evidence"
    assert session.calls==[]


def test_doctor_model_present():
    client=QwenLocalClient(session=Session())
    assert client.check_connection()["installed"]


def test_missing_model():
    client=QwenLocalClient(session=Session(models=["some-other-model"]))
    assert client.check_connection()["installed"] is False


def test_connection_error():
    class NoServer(Session):
        def post(self,url,*,json,timeout):
            raise requests.exceptions.ConnectionError()
    with pytest.raises(RuntimeError,match="ollama serve"):
        QwenLocalClient(session=NoServer()).ask_with_evidence("Hiệu lực?",example())


def test_no_cloud_keys_required(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY",raising=False)
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    assert QwenLocalClient(session=Session()).ask_with_evidence("Hiệu lực?",example()).text
