from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from weakref import finalize

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores.utils import maximal_marginal_relevance
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL

ROOT = Path(__file__).resolve().parent.parent
COLLECTION = "reports"


class Store:
    def __init__(self, path):
        self.client = QdrantClient(path=str(path))
        # Release the local storage lock while Python can still import portalocker.
        self._cleanup = finalize(self, self.client.close)

    def close(self):
        self._cleanup()

    @cached_property
    def encoder(self):
        return SentenceTransformer(EMBEDDING_MODEL)

    def documents(self):
        offset = None
        while True:
            points, offset = self.client.scroll(COLLECTION, offset=offset, limit=256)
            for point in points:
                yield as_document(point)
            if offset is None:
                break

    def remove(self, doc_id):
        selector = models.Filter(must=[models.FieldCondition(
            key="doc_id", match=models.MatchValue(value=doc_id)
        )])
        self.client.delete(COLLECTION, points_selector=selector, wait=True)


def as_document(point):
    payload = dict(point.payload)
    return Document(page_content=payload.pop("text"), metadata=payload)


@contextmanager
def retrieval_stage(manager, name, **inputs):
    """Report timings under the retriever without sending raw vectors."""
    span = manager.get_child().on_chain_start(None, inputs, name=name)
    outputs = {}
    try:
        yield outputs
    except Exception as exc:
        span.on_chain_error(exc)
        raise
    else:
        span.on_chain_end(outputs)


class DenseRetriever(BaseRetriever):
    store: Store
    use_mmr: bool = True
    fetch_limit: int = 20

    def _get_relevant_documents(self, query, *, run_manager):
        with retrieval_stage(run_manager, "Query embedding", model=EMBEDDING_MODEL) as output:
            vector = self.store.encoder.encode(query)
            output["dimensions"] = len(vector)
        with retrieval_stage(run_manager, "Qdrant search", limit=self.fetch_limit) as output:
            points = self.store.client.query_points(
                COLLECTION, query=vector.tolist(), limit=self.fetch_limit, with_vectors=self.use_mmr
            ).points
            output["candidates"] = len(points)
        if not self.use_mmr:
            return [as_document(point) for point in points[:10]]
        with retrieval_stage(run_manager, "MMR selection", k=10, lambda_mult=0.7) as output:
            order = maximal_marginal_relevance(
                np.asarray(vector), [point.vector for point in points], lambda_mult=0.7, k=10
            )
            output["selected_ranks"] = [int(i) + 1 for i in order]
        return [as_document(points[i]) for i in order]


def load_vector_store():
    """Open the prepared index for serving or evaluation."""
    path = ROOT / "qdrant_data"
    message = "No indexed reports found. Add reports and run make ingest first."
    if not path.is_dir():
        raise RuntimeError(message)
    store = Store(path)
    try:
        if not store.client.collection_exists(COLLECTION) or not store.client.count(COLLECTION).count:
            raise RuntimeError(message)
    except Exception:
        store.close()
        raise
    return store
