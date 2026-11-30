from collections.abc import Callable
from pathlib import Path

from src.config import DATA_PATH


def run_pipeline(data_dir: str | Path | None = None) -> Callable[[str], dict]:
    """Initialize a RAG pipeline and return its query function."""
    from sentence_transformers import CrossEncoder

    from src.generate_answer import build_generation_chain, generate_answer
    from src.process_docs import build_documents
    from src.qa_chain import get_retriever, rerank_documents

    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / DATA_PATH
    chunks = build_documents(str(data_dir), max_chunk_size=600, chunk_overlap=50)
    if not chunks:
        raise ValueError(f"No document chunks found in {data_dir}")

    retriever = get_retriever(chunks)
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
