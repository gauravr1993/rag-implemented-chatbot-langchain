"""Passage-ranking metrics against report and evidence-span annotations."""
from statistics import mean

from src.manifest import document_id


def evidence_matches(doc, labels):
    text = " ".join(doc.page_content.casefold().split())
    return [i for i, label in enumerate(labels)
            if doc.metadata["doc_id"] == document_id(label["report"])
            and " ".join(label["quote"].casefold().split()) in text]


def ranking_metrics(documents, labels, k=5):
    if not labels or k < 1:
        raise ValueError("Provide evidence labels and positive k")
    ranks = [evidence_matches(doc, labels) for doc in documents[:k]]
    return metrics_from_matches(ranks, len(labels), k)


def metrics_from_matches(ranks, label_count, k):
    first = next((rank for rank, hits in enumerate(ranks, 1) if hits), None)
    return {"precision": sum(bool(hits) for hits in ranks) / k,
            "recall": len({i for hits in ranks for i in hits}) / label_count,
            "mrr": 1 / first if first else 0.0}


def macro_average(rows):
    return {metric: mean(row[metric] for row in rows) for metric in rows[0]}
