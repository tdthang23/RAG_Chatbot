"""Minimal command-line interface for the E0-only TMU demo."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .io import config, passages


def create_runtime(cfg: dict):
    from .retrieval import HybridRetriever
    from .llm import QwenLocalClient
    from .engine import E0Engine

    corpus = passages(Path(cfg["output_dir"]) / "passages.jsonl")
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
    parser = argparse.ArgumentParser(description="TMU E0 chatbot: ingest, index, ask, doctor")
    parser.add_argument("command", choices=["ingest", "index", "ask", "report", "doctor"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--question")
    args = parser.parse_args(argv)
    cfg = config(args.config)

    if args.command == "ingest":
        from .ingestion.pipeline import build
        report = build(cfg)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if report["documents_failed"] else 0
    if args.command == "index":
        from .retrieval import index_corpus
        path = Path(cfg["output_dir"]) / "passages.jsonl"
        print(json.dumps(index_corpus(passages(path), cfg, path), ensure_ascii=False, indent=2))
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
