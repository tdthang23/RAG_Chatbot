"""Reproducible evaluation of the actual E0 pipeline, not an LLM-as-judge."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Any

from .io import scoped_passages

CITATION_RE = re.compile(r"\[(?:PASSAGE\s+)?((?:DOC_[^\s\]]+_P\d+)|PASSAGE_ID)\]", re.I)
# Word-level scoring is deliberately transparent, not semantic accuracy.
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?%?|[^\W\d_]+|[/]", re.UNICODE)
ABSTENTION_PHRASES = (
    "không đủ bằng chứng", "chưa đủ bằng chứng", "chưa có đủ bằng chứng",
    "không có bằng chứng", "chưa có bằng chứng", "không đủ thông tin",
    "chưa đủ thông tin", "không có thông tin", "chưa có thông tin",
    "không thể xác định", "chưa thể xác định", "không xác định được",
    "chưa xác định được", "không được cung cấp", "không cung cấp thông tin",
    "không tìm thấy", "chưa tìm thấy", "không thuộc phạm vi", "không thể tra cứu",
    "không thể cung cấp", "không có dữ liệu", "chưa có dữ liệu", "không thể biết",
)


def tokens(text: str) -> list[str]:
    clean = CITATION_RE.sub("", unicodedata.normalize("NFKC", str(text)).casefold())
    result = []
    for t in TOKEN_RE.findall(clean):
        if t[0].isdigit():
            suffix = "%" if t.endswith("%") else ""
            value = format(Decimal(t.rstrip("%").replace(",", ".")), "f")
            t = (value.rstrip("0").rstrip(".") if "." in value else value) + suffix
        result.append(t)
    return result


def phrase_present(text: str, phrase: str) -> bool:
    a, b = " ".join(tokens(text)), " ".join(tokens(phrase))
    return bool(b) and f" {b} " in f" {a} "


def exact_match(answer: str, gold: str) -> float:
    return float(tokens(answer) == tokens(gold))


def token_f1(answer: str, gold: str) -> float:
    a, b = tokens(answer), tokens(gold)
    if not a or not b:
        return float(a == b)
    count = sum((Counter(a) & Counter(b)).values())
    return 2 * count / (len(a) + len(b))


def fact_hits(answer: str, facts: list[dict]) -> list[bool]:
    return [any(all(phrase_present(answer, term) for term in group)
                for group in fact["alternatives"]) for fact in facts]


def abstention_signal(answer: str) -> float:
    return float(any(phrase_present(answer, x) for x in ABSTENTION_PHRASES))


def ranked_scores(ranked: list[str], gold_ids: list[str], ks: list[int]) -> dict[str, float]:
    gold = set(gold_ids)
    if not gold:
        return {}
    ranking = list(dict.fromkeys(ranked))
    result: dict[str, float] = {}
    for k in ks:
        top = ranking[:k]
        hits = [int(pid in gold) for pid in top]
        n = sum(hits)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
        dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
        result.update({
            f"hit@{k}": float(n > 0),
            f"recall@{k}": n / len(gold),
            f"precision@{k}": n / k,
            f"mrr@{k}": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
            f"ndcg@{k}": dcg / ideal,
            f"all_gold@{k}": float(n == len(gold)),
        })
    return result


def score_prediction(qa: dict, prediction: dict, ks: list[int], *, retrieval_only=False) -> dict:
    gold = set(qa["gold_evidence_ids"])
    context = set(prediction["evidence_ids"])
    scores = ranked_scores(prediction["ranked_candidate_ids"], list(gold), ks)
    if qa["answerable"]:
        scores["context_recall"] = len(gold & context) / len(gold)
        scores["context_all_gold"] = float(gold <= context)
    if retrieval_only:
        return scores
    answer = prediction["answer"]
    cited = set(CITATION_RE.findall(answer))
    scores["citation_present"] = float(bool(cited))
    scores["invalid_citation_present"] = float(bool(cited - context))
    if cited:
        scores["citation_validity"] = len(cited & context) / len(cited)
    scores["abstention_signal"] = abstention_signal(answer)
    if qa["answerable"]:
        hits = fact_hits(answer, qa["required_facts"])
        scores.update({
            "exact_match": exact_match(answer, qa["gold_answer"]),
            "token_f1": token_f1(answer, qa["gold_answer"]),
            "fact_coverage_heuristic": sum(hits) / len(hits),
            "all_facts_heuristic": float(all(hits)),
            "all_gold_cited": float(gold <= cited),
            "gold_citation_recall": len(gold & cited) / len(gold),
            "gold_citation_precision": len(gold & cited) / len(cited) if cited else 0.0,
        })
    return scores


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_dataset(path: Path | str, corpus: list[dict]) -> list[dict]:
    """Fail fast if labels or passages do not match the actual corpus."""
    corpus_by_id = {p["passage_id"]: p for p in corpus}
    rows, seen, questions = [], set(), set()
    with Path(path).open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                q = json.loads(line)
                qa_id = q["qa_id"]
                assert isinstance(qa_id, str) and qa_id and qa_id not in seen, "QA ID không hợp lệ/trùng"
                normalized_question = " ".join(tokens(q["question"]))
                assert normalized_question and normalized_question not in questions, "câu hỏi rỗng/trùng"
                assert isinstance(q["answerable"], bool), "answerable phải là boolean"
                assert all(isinstance(q[k], str) and q[k].strip()
                           for k in ("topic", "question_type", "gold_answer")), "thiếu nhãn/đáp án"
                ids, evidence, facts = q["gold_evidence_ids"], q["gold_evidence"], q["required_facts"]
                assert isinstance(ids, list) and isinstance(evidence, list) and isinstance(facts, list)
                if q["answerable"]:
                    assert ids and facts and len(ids) == len(set(ids)), "thiếu bằng chứng/facts hoặc ID trùng"
                    assert ids == [e["passage_id"] for e in evidence], "gold evidence không khớp"
                    for fact in facts:
                        groups = fact["alternatives"]
                        assert groups and all(g and all(isinstance(t, str) and tokens(t) for t in g) for g in groups), "fact rỗng"
                    for ev in evidence:
                        p = corpus_by_id[ev["passage_id"]]
                        assert ev["raw_text_sha256"] == _sha(p["raw_text"]), "nội dung passage đã thay đổi"
                        assert ev["version_id"] == p["version_id"], "version_id không khớp"
                        assert ev["document_id"] == p["document_id"], "document_id không khớp"
                        assert ev["quote"] == p["raw_text"], "trích đoạn gold không khớp corpus"
                        assert ev["document_number"] == p["metadata"]["document_number"], "số hiệu không khớp"
                        assert ev["source_file"] == p["source_file"], "tệp nguồn không khớp"
                        if "source_locator" in ev:
                            assert ev["source_locator"] == p.get("source_locator"), "vị trí không khớp"
                    assert all(fact_hits(q["gold_answer"], facts)), "đáp án chuẩn không khớp các fact marker"
                else:
                    assert not (ids or evidence or facts), "negative không được gán gold evidence"
                    assert q.get("abstention_reason"), "thiếu lý do không trả lời"
                seen.add(qa_id)
                questions.add(normalized_question)
                rows.append(q)
            except (KeyError, TypeError, ValueError, AssertionError, AttributeError) as exc:
                raise ValueError(f"Dataset không hợp lệ tại dòng {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("Dataset rỗng")
    return rows


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    ordered = sorted(xs)
    return {"n": len(xs), "mean": statistics.mean(xs), "median": statistics.median(xs),
            "p95": ordered[max(0, math.ceil(0.95 * len(xs)) - 1)]}


def summarize(results: list[dict]) -> dict:
    values: dict[str, list[float]] = defaultdict(list)
    timings: dict[str, list[float]] = defaultdict(list)
    success = [r for r in results if r["status"] == "ok"]
    for r in success:
        for key, v in r["metrics"].items():
            values[key].append(v)
        for key in ("retrieval_sec", "generation_sec", "latency_sec", "tokens"):
            if r.get(key) is not None:
                timings[key].append(r[key])
    return {
        "attempted": len(results), "successful": len(success), "failed": len(results) - len(success),
        "error_rate": (len(results) - len(success)) / len(results) if results else None,
        "answerable_attempted": sum(r["answerable"] for r in results),
        "unanswerable_attempted": sum(not r["answerable"] for r in results),
        "answerable_successful": sum(r["answerable"] for r in success),
        "unanswerable_successful": sum(not r["answerable"] for r in success),
        "metrics": {k: {"mean": statistics.mean(v), "n": len(v)} for k, v in sorted(values.items())},
        "performance": {k: _stats(v) for k, v in sorted(timings.items())},
    }


def evaluate(cfg: dict, *, dataset: str | Path, output_dir: str | Path, ks: list[int],
             limit: int | None = None, retrieval_only=False, validate_only=False) -> int:
    corpus = scoped_passages(cfg)
    rows = load_dataset(dataset, corpus)
    if any(k <= 0 or k > cfg["retrieval"].get("candidate_k", 30) for k in ks):
        raise ValueError("--ks phải dương và không vượt retrieval.candidate_k")
    ks = sorted(set(ks))
    if limit is not None and limit <= 0:
        raise ValueError("--limit phải dương")
    chosen = rows[:limit]
    corpus_path = Path(cfg["output_dir"]) / "passages.jsonl"
    corpus_sha = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
    dataset_sha = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
    validated = {"dataset": str(dataset), "dataset_sha256": dataset_sha,
                 "corpus_sha256": corpus_sha, "corpus_passages": len(corpus),
                 "dataset_count": len(rows), "answerable_count": sum(r["answerable"] for r in rows),
                 "selected_count": len(chosen), "gold_evidence_verified": True}
    print(json.dumps(validated, ensure_ascii=False, indent=2), flush=True)
    if validate_only:
        return 0

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.jsonl", "results.csv", "summary.json"):
        if (out / name).exists():
            raise FileExistsError(f"Kết quả đã tồn tại tại {out}. Chọn --output-dir mới.")
    from .engine import E0Engine
    from .retrieval import HybridRetriever
    retriever = HybridRetriever(corpus, cfg)
    llm = None
    results = []
    try:
        if not retrieval_only:
            from .llm import QwenLocalClient
            llm = QwenLocalClient(**cfg.get("llm", {}))
            if not llm.check_connection()["installed"]:
                raise RuntimeError(f"Chưa có model {llm.model} trên Ollama.")
        opts = cfg["retrieval"]
        engine = E0Engine(retriever, llm, top_k=opts.get("top_k", 5),
                          candidate_k=opts.get("candidate_k", 30))
        with (out / "predictions.jsonl").open("x", encoding="utf-8") as f:
            for i, q in enumerate(chosen, 1):
                base = {k: q[k] for k in ("qa_id", "topic", "question_type", "answerable",
                                         "question", "gold_answer", "gold_evidence_ids")}
                try:
                    if retrieval_only:
                        start = perf_counter()
                        ranked, context = engine.retrieve_context(q["question"])
                        p = {"ranked_candidate_ids": [x["passage_id"] for x in ranked],
                             "evidence_ids": [x["passage_id"] for x in context],
                             "retrieval_sec": perf_counter() - start}
                    else:
                        p = engine.ask(q["question"])
                        p["cited_ids"] = list(dict.fromkeys(CITATION_RE.findall(p["answer"])))
                        p["fact_hits"] = fact_hits(p["answer"], q["required_facts"])
                    metrics = score_prediction(q, p, ks, retrieval_only=retrieval_only)
                    row = {**base, **p, "metrics": metrics, "status": "ok", "error": ""}
                except Exception as exc:
                    row = {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}", "metrics": {}}
                results.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{i}/{len(chosen)}] {q['qa_id']}: {row['status']}"
                      + (f" — {row['error']}" if row["error"] else ""), flush=True)
        summary = {
            **validated, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline": "E0", "evaluation_mode": "retrieval_only" if retrieval_only else "end_to_end",
            "retrieval_config": cfg["retrieval"], "model": llm.model if llm else None,
            "generation_config": {k: v for k, v in cfg.get("llm", {}).items()
                                  if k not in {"base_url"}} if llm else None,
            "ks": ks, "overall": summarize(results),
            "by_answerability": {str(v).lower(): summarize([r for r in results if r["answerable"] == v])
                                 for v in (True, False)},
            "by_topic": {t: summarize([r for r in results if r["topic"] == t])
                         for t in sorted({r["topic"] for r in results})},
            "by_question_type": {t: summarize([r for r in results if r["question_type"] == t])
                                 for t in sorted({r["question_type"] for r in results})},
            "metric_policy": "Means are over successful, applicable questions only; n is denominator. "
                             "Fact coverage and abstention are lexical heuristics; no semantic judge.",
        }
        export_csv(out / "results.csv", results)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Kết quả: {out / 'summary.json'}", flush=True)
        return int(any(r["status"] != "ok" for r in results))
    finally:
        retriever.close()
        if llm is not None:
            llm.close()


def export_csv(path: Path, rows: list[dict]) -> None:
    metrics = sorted({key for r in rows for key in r["metrics"]})
    columns = ["qa_id", "topic", "question_type", "answerable", "status", "question",
               "gold_answer", "answer", "gold_evidence_ids", "ranked_candidate_ids", "evidence_ids",
               "cited_ids", "error", "model", "retrieval_sec", "generation_sec", "latency_sec", "tokens",
               *metrics, "human_correctness_0_1", "human_groundedness_0_1", "human_abstention_0_1", "human_notes"]
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            flat = {**r, **r["metrics"]}
            writer.writerow({k: json.dumps(flat[k], ensure_ascii=False) if isinstance(flat.get(k), (list, dict))
                             else flat.get(k, "") for k in columns})
