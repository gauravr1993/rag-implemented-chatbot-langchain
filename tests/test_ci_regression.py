"""Exercise the real retrieval stack on a disposable, versioned CI corpus."""
import json
from unittest.mock import patch

from sentence_transformers import CrossEncoder

from evals.metrics import macro_average, ranking_metrics
from src.ingest import ingest
from src.qa_chain import build_hybrid_retriever, rerank_documents
from src.vector_store import ROOT, Store


def test_hybrid_regression(tmp_path):
    reports = json.loads((ROOT / "evals/ci_reports.json").read_text())
    cases = json.loads((ROOT / "eval_scripts/retrieval_benchmark.json").read_text())
    labeled = [case for case in cases if case["evidence"]]
    assert len(labeled) == 15, "Review the regression baseline when changing benchmark coverage"
    directory = tmp_path / "reports"
    directory.mkdir()
    for filename, content in reports.items():
        (directory / filename).write_text(content, encoding="utf-8")
    store = Store(tmp_path / "vectors")
    try:
        with patch("src.ingest.flush"):
            ingest(store, directory, tmp_path / "manifest.db")
        hybrid = build_hybrid_retriever(store)
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        rows = []
        for case in labeled:
            query = case["query"]
            docs = rerank_documents(reranker, hybrid.invoke(query), query, top_k=5)
            rows.append(ranking_metrics(docs, case["evidence"], k=5))
    finally:
        store.close()
    scores = macro_average(rows)
    print("CI hybrid + reranker @5", scores)
    check_scores(scores)


def check_scores(scores):
    floors = {"precision": 0.23, "recall": 0.95, "mrr": 0.90}
    for metric, minimum in floors.items():
        assert scores[metric] >= minimum, f"{metric}@5 fell below {minimum}: {scores}"
