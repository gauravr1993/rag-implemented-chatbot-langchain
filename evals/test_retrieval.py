import json

from datetime import datetime, timezone
from src.evaluation_audit import publish

from evals.metrics import macro_average, ranking_metrics
from src.vector_store import DenseRetriever, ROOT, load_vector_store


def test_golden_retrieval():
    cases = json.loads((ROOT / "eval_scripts/retrieval_benchmark.json").read_text())
    store = load_vector_store()
    try:
        retriever = DenseRetriever(store=store)
        rows = [ranking_metrics(retriever.invoke(case["query"]), case["evidence"])
                for case in cases if case["evidence"]]
    finally:
        store.close()
    scores = macro_average(rows)
    # Conservative regression floors for the small, evidence-labeled corpus.
    floors = {"precision": 0.05, "recall": 0.20, "mrr": 0.15}
    print(f"\nMetric@5    Observed    Minimum    ({len(rows)} labeled queries)")
    for metric, score in scores.items():
        print(f"{metric:10}  {score:8.3f}   {floors[metric]:8.3f}")
    directory = ROOT / "eval_scripts/results"
    directory.mkdir(exist_ok=True)
    path = directory / f"dense_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    queries = [dict(query=case["query"], modes={"Qdrant": row})
               for case, row in zip((case for case in cases if case["evidence"]), rows)]
    path.write_text(json.dumps(dict(dataset="retrieval_benchmark.json", k=5, dense_mode="mmr20",
                                    summary=[dict(mode="Qdrant", **scores)], queries=queries)))
    publish(path)
    assert all(scores[key] >= floor for key, floor in floors.items()), scores
