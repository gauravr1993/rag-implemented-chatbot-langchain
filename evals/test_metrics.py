import pytest
from langchain_core.documents import Document

from evals.metrics import ranking_metrics
from src.manifest import document_id


def test_ranking_counts_distinct_evidence_and_requires_correct_report():
    labels = [{"report": "a.txt", "quote": "first fact"},
              {"report": "b.txt", "quote": "second fact"}]
    docs = [Document(page_content="First\nfact", metadata={"doc_id": document_id(path)})
            for path in ("wrong.txt", "a.txt", "a.txt")]
    assert ranking_metrics(docs, labels) == pytest.approx(
        {"precision": 2 / 5, "recall": 1 / 2, "mrr": 1 / 2}
    )
