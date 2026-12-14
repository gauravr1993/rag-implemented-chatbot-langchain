"""Run with python -m eval_scripts.compare_retrieval against the published index."""
import argparse
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

from sentence_transformers import CrossEncoder
from evals.metrics import evidence_matches, metrics_from_matches
from src.qa_chain import build_hybrid_retriever, rerank_documents
from src.vector_store import load_vector_store

ROOT = Path(__file__).resolve().parent
K = 5


def timed(call, *args):
    start = perf_counter()
    result = call(*args)
    return result, (perf_counter() - start) * 1000


def assess(docs, labels):
    ranked = []
    matched = set()
    for doc in docs[:K]:
        report = Path(doc.metadata.get("source", "")).name
        hits = evidence_matches(doc, labels)
        matched.update(hits)
        ranked.append(dict(report=report, section=doc.metadata.get("section"),
                           text=doc.page_content, evidence_ids=hits))
    ranks = [item["evidence_ids"] for item in ranked]
    metrics = metrics_from_matches(ranks, len(labels), K) if labels else {}
    return dict(ranked=ranked, hit=int(bool(matched)), rr=metrics.get("mrr", 0),
                precision_at_1=int(bool(ranks and ranks[0])) if labels else None,
                precision_at_5=metrics.get("precision"), recall_at_5=metrics.get("recall"),
                matched_evidence_ids=sorted(matched))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-abstention", action="store_true",
                        help="Also generate answers for unsupported questions for manual review")
    parser.add_argument("--dataset", type=Path, default=ROOT / "retrieval_benchmark.json",
                        help="Path to a labeled retrieval benchmark JSON file")
    parser.add_argument("--dense-mode", choices=("mmr20", "mmr10", "cosine10"), default="mmr20",
                        help="Dense branch: MMR over 20 or 10 candidates, or raw cosine top 10")
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    store = load_vector_store()
    if store is None:
        raise SystemExit("Ingest the reports before running the benchmark.")
    hybrid = build_hybrid_retriever(store, use_mmr=args.dense_mode != "cosine10",
                                    fetch_limit=20 if args.dense_mode == "mmr20" else 10)
    dense, lexical = hybrid.retrievers
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    # Exclude one-time model warmup from query latency.
    warm = hybrid.invoke("soil moisture")
    rerank_documents(reranker, warm, "soil moisture", K)
    generator = None
    if args.check_abstention:
        from src.generate_answer import build_generation_chain, generate_answer
        generator = build_generation_chain()
    runs = []
    for case in cases:
        query = case["query"]
        modes = {}
        for name, engine in (("BM25", lexical), ("Qdrant", dense)):
            docs, ms = timed(engine.invoke, query)
            modes[name] = dict(ms=ms, **assess(docs, case["evidence"]))
        candidates, ms = timed(hybrid.invoke, query)
        modes["Hybrid"] = dict(ms=ms, **assess(candidates, case["evidence"]))
        reranked, extra = timed(rerank_documents, reranker, candidates, query, K)
        modes["Hybrid + reranker"] = dict(ms=ms + extra, **assess(reranked, case["evidence"]))
        record = dict(**case, modes=modes)
        if generator is not None and not case["evidence"]:
            record["abstention_review"] = generate_answer(query, reranked, generator)["answer"]
        runs.append(record)
    summary = []
    for name in modes:
        labeled = [r["modes"][name] for r in runs if r["evidence"]]
        times = sorted(r["modes"][name]["ms"] for r in runs)
        summary.append(dict(mode=name, hit_at_5=mean(r["hit"] for r in labeled),
                            precision_at_1=mean(r["precision_at_1"] for r in labeled),
                            precision_at_5=mean(r["precision_at_5"] for r in labeled),
                            recall_at_5=mean(r["recall_at_5"] for r in labeled),
                            mrr_at_5=mean(r["rr"] for r in labeled),
                            p95_ms=times[ceil(.95 * len(times)) - 1]))
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    path = directory / f"retrieval_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    path.write_text(json.dumps(dict(k=K, dataset=args.dataset.name, dense_mode=args.dense_mode, summary=summary, queries=runs), indent=2))
    print("Mode                 Hit@5    Precision@1    Precision@5    Recall@5    MRR@5    p95 ms")
    for row in summary:
        print(f"{row['mode']:20} {row['hit_at_5']:.3f}    {row['precision_at_1']:11.3f}    {row['precision_at_5']:11.3f}    "
              f"{row['recall_at_5']:8.3f}    {row['mrr_at_5']:.3f}    {row['p95_ms']:.1f}")
    print(path)
    from src.evaluation_audit import publish
    publish(path)


if __name__ == "__main__":
    main()
