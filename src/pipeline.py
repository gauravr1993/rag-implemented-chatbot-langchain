from collections.abc import Callable
from time import perf_counter

from langchain_core.callbacks import get_usage_metadata_callback
from langsmith import traceable


def run_pipeline() -> Callable[[str], dict]:
    """Initialize a RAG pipeline and return its query function."""
    from sentence_transformers import CrossEncoder

    from src.generate_answer import build_generation_chain, generate_answer
    from src.vector_store import load_vector_store
    from src.qa_chain import build_hybrid_retriever, rerank_documents

    store = load_vector_store()
    try:
        store.encoder.encode("Warm up the query encoder")
        retriever = build_hybrid_retriever(store)
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        generation_chain = build_generation_chain()
    except Exception:
        store.close()
        raise

    return build_query(retriever, reranker, generation_chain, generate_answer, rerank_documents)


def build_query(retriever, reranker, generation_chain, generate_answer, rerank_documents):
    """Keep model objects outside the traced inputs."""
    @traceable(name="Rerank candidates")
    def rerank(query, candidates):
        return rerank_documents(reranker, candidates, query, top_k=5) if candidates else []

    @traceable(name="Generate grounded answer")
    def generate(query, passages):
        return generate_answer(query, passages, generation_chain)

    @traceable(name="Agribot query")
    def rag_pipeline(query: str, *, trace=False) -> dict:
        start = perf_counter()
        retrieved_docs = retriever.invoke(query, config={"run_name": "Hybrid retrieval"})
        retrieved = perf_counter()
        reranked_docs = rerank(query, retrieved_docs)
        reranked = perf_counter()
        with get_usage_metadata_callback() as usage:
            result = generate(query, reranked_docs)
        if trace:
            finished = perf_counter()
            ranks = {id(doc): rank for rank, doc in enumerate(reranked_docs, 1)}
            result["trace"] = dict(query=query, answer=result["answer"], sources=result["sources"],
                token_usage=usage.usage_metadata,
                candidates=[dict(hybrid_rank=i, final_rank=ranks.get(id(doc)),
                                 metadata=doc.metadata, content=doc.page_content)
                            for i, doc in enumerate(retrieved_docs, 1)],
                elapsed_ms=dict(total=(finished-start)*1000, retrieval=(retrieved-start)*1000, reranking=(reranked-retrieved)*1000,
                                generation=(finished-reranked)*1000))
        return result

    return rag_pipeline
