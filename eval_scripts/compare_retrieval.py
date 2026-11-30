"""Run with python -m eval_scripts.compare_retrieval against the published index."""
import argparse
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

from sentence_transformers import CrossEncoder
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
        hits = [i for i, label in enumerate(labels)
                if report == label["report"] and label["quote"].casefold() in doc.page_content.casefold()]
        matched.update(hits)
        ranked.append(dict(report=report, section=doc.metadata.get("section"),
                           text=doc.page_content, evidence_ids=hits))
    first = next((i for i, item in enumerate(ranked, 1) if item["evidence_ids"]), None)
    return dict(ranked=ranked, hit=int(bool(first)), rr=1 / first if first else 0,
                matched_evidence_ids=sorted(matched))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-abstention", action="store_true",
                        help="Also generate answers for unsupported questions for manual review")
    args = parser.parse_args()
    cases = json.loads((ROOT / "retrieval_benchmark.json").read_text())
    store = load_vector_store()
    if store is None:
        raise SystemExit("Ingest the reports before running the benchmark.")
    hybrid = build_hybrid_retriever(store)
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
        for name, engine in (("BM25", lexical), ("FAISS", dense)):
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
                            mrr_at_5=mean(r["rr"] for r in labeled),
                            p95_ms=times[ceil(.95 * len(times)) - 1]))
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    path = directory / f"retrieval_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    path.write_text(json.dumps(dict(summary=summary, queries=runs), indent=2))
    print("Mode                 Hit@5    MRR@5    p95 ms")
    for row in summary:
        print(f"{row['mode']:20} {row['hit_at_5']:.3f}    {row['mrr_at_5']:.3f}    {row['p95_ms']:.1f}")
    print(path)


if __name__ == "__main__":
    main()
