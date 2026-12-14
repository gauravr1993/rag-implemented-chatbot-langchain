from collections.abc import Callable
from time import perf_counter



def run_pipeline() -> Callable[[str], dict]:
    """Initialize a RAG pipeline and return its query function."""
    from sentence_transformers import CrossEncoder

    from src.generate_answer import build_generation_chain, generate_answer
    from src.vector_store import load_vector_store
    from src.qa_chain import build_hybrid_retriever, rerank_documents

    store = load_vector_store()
    try:
        retriever = build_hybrid_retriever(store)
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        generation_chain = build_generation_chain()
    except Exception:
        store.close()
        raise

    def rag_pipeline(query: str, *, trace=False) -> dict:
        start = perf_counter()
        retrieved_docs = retriever.invoke(query)
        retrieved = perf_counter()
        reranked_docs = (
            rerank_documents(reranker, retrieved_docs, query, top_k=5)
            if retrieved_docs
            else []
        )
        reranked = perf_counter()
        result = generate_answer(query, reranked_docs, generation_chain)
        if trace:
            finished = perf_counter()
            ranks = {id(doc): rank for rank, doc in enumerate(reranked_docs, 1)}
            result["trace"] = dict(query=query, answer=result["answer"], sources=result["sources"],
                candidates=[dict(hybrid_rank=i, final_rank=ranks.get(id(doc)),
                                 metadata=doc.metadata, content=doc.page_content)
                            for i, doc in enumerate(retrieved_docs, 1)],
                elapsed_ms=dict(retrieval=(retrieved-start)*1000, reranking=(reranked-retrieved)*1000,
                                generation=(finished-reranked)*1000))
        return result

    return rag_pipeline
