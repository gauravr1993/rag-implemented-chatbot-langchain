from collections.abc import Callable
from pathlib import Path

from src.config import DATA_PATH


def run_pipeline(data_dir: str | Path | None = None) -> Callable[[str], dict]:
    """Initialize a RAG pipeline and return its query function."""
    from sentence_transformers import CrossEncoder

    from src.generate_answer import build_generation_chain, generate_answer
    from src.ingest import ingest
    from src.vector_store import ROOT, load_vector_store
    from src.qa_chain import build_hybrid_retriever, rerank_documents

    store = load_vector_store()
    ingest(store, data_dir or ROOT / DATA_PATH, ROOT / "manifest.db")
    retriever = build_hybrid_retriever(store)
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    generation_chain = build_generation_chain()

    def rag_pipeline(query: str) -> dict:
        retrieved_docs = retriever.invoke(query)
        reranked_docs = (
            rerank_documents(reranker, retrieved_docs, query, top_k=5)
            if retrieved_docs
            else []
        )
        return generate_answer(query, reranked_docs, generation_chain)

    return rag_pipeline
