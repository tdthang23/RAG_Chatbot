"""A single baseline E0 pipeline: hybrid retrieval -> local Qwen answer."""
from __future__ import annotations
from time import perf_counter


class E0Engine:
    def __init__(self, retriever, llm, *, top_k: int = 5, candidate_k: int = 30):
        self.retriever = retriever
        self.llm = llm
        self.top_k = int(top_k)
        self.candidate_k = int(candidate_k)
        if not (0 < self.top_k <= self.candidate_k):
            raise ValueError("top_k phải dương và không vượt candidate_k")

    def ask(self, question: str) -> dict:
        question = str(question).strip()
        if not question:
            raise ValueError("Câu hỏi không được để trống")
        start = perf_counter()
        candidates = self.retriever.retrieve(question, self.candidate_k)
        retrieved_at = perf_counter()
        evidence = candidates[:self.top_k]
        # If a list exceeded chunk budget, retrieve its neighbouring parts
        # from the same semantic group before asking the LLM.
        if hasattr(self.retriever, "expand_evidence"):
            evidence = self.retriever.expand_evidence(evidence)
        response = self.llm.ask_with_evidence(question, evidence)
        finished_at = perf_counter()
        return {
            "question": question,
            "answer": response.text,
            "evidence_ids": [p["passage_id"] for p in evidence],
            "sources": [
                {"passage_id": p["passage_id"], "source_file": p.get("source_file"),
                 "source_locator": p.get("source_locator", [])}
                for p in evidence
            ],
            "model": response.model,
            "tokens": response.total_tokens,
            "retrieval_sec": round(retrieved_at - start, 3),
            "generation_sec": round(finished_at - retrieved_at, 3),
            "latency_sec": round(finished_at - start, 3),
        }
