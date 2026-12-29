"""Minimal command-line interface for the E0-only student document assistant."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .io import config, scoped_passages


def create_runtime(cfg: dict):
    from .retrieval import HybridRetriever
    from .llm import QwenLocalClient
    from .engine import E0Engine

    corpus = scoped_passages(cfg)
    retriever = HybridRetriever(corpus, cfg)
    try:
        llm = QwenLocalClient(**cfg.get("llm", {}))
    except Exception:
        retriever.close()
        raise
    opts = cfg["retrieval"]
    engine = E0Engine(retriever, llm,
                      top_k=opts.get("top_k", 5),
                      candidate_k=opts.get("candidate_k", 30))
    return engine, retriever, llm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Edu Assist E0 chatbot: ingest, index, ask, doctor, evaluate")
    parser.add_argument("command", choices=["ingest", "index", "ask", "report", "doctor", "evaluate"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--question")
    parser.add_argument("--dataset", default="data/evaluation/qa_moet_100.jsonl")
    parser.add_argument("--output-dir", default="data/evaluation/results/pilot")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = config(args.config)

    if args.command == "evaluate":
        from .evaluation import evaluate
        return evaluate(cfg, dataset=args.dataset, output_dir=args.output_dir, ks=args.ks,
                        limit=args.limit, retrieval_only=args.retrieval_only, validate_only=args.validate_only)

    if args.command == "ingest":
        from .ingestion.pipeline import build
        report = build(cfg)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if report["documents_failed"] or not report["passages"] else 0
    if args.command == "index":
        from .retrieval import index_corpus
        path = Path(cfg["output_dir"]) / "passages.jsonl"
        print(json.dumps(index_corpus(scoped_passages(cfg), cfg, path), ensure_ascii=False, indent=2))
        return 0
    if args.command == "report":
        path = Path(cfg["output_dir"]) / "quality_report.json"
        print(path.read_text(encoding="utf-8"))
        return 0
    if args.command == "doctor":
        from .llm import QwenLocalClient
        llm = QwenLocalClient(**cfg.get("llm", {}))
        try:
            report = llm.check_connection()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["installed"] else 1
        finally:
            llm.close()

    if not args.question:
        parser.error("Lệnh ask cần --question")
    engine, retriever, llm = create_runtime(cfg)
    try:
        result = engine.ask(args.question)
        # CLI includes provenance; the UI presents readable source cards.
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        retriever.close()
        llm.close()
