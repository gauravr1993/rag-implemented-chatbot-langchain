import os

from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from src.reliability import ReliableChatGroq

from src.vector_store import DenseRetriever

try:
    from langchain_classic.retrievers import EnsembleRetriever
except ModuleNotFoundError:
    from langchain.retrievers import EnsembleRetriever

load_dotenv()


def get_llm():
    return ReliableChatGroq(
        timeout=15.0,
        max_retries=0,
        model="openai/gpt-oss-120b",
        temperature=0.1,
        api_key=os.getenv("GROQ_API_KEY")
    )

def build_hybrid_retriever(vectordb, *, use_mmr=True, fetch_limit=20):
    dense_retriever = DenseRetriever(store=vectordb, use_mmr=use_mmr, fetch_limit=fetch_limit)
    docs = list(vectordb.documents())
    if not docs:
        raise ValueError("No indexed chunks. Run make ingest after adding reports.")
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 5

    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[0.7, 0.3]
    )

def rerank_documents(reranker, retrieved_docs, query, top_k=5):
    """Reranks documents using the reranker and returns the top_k documents."""
    final_docs = [el.page_content for el in retrieved_docs]
    results = reranker.rank(query, final_docs)
    top_docs = [retrieved_docs[hit["corpus_id"]] for hit in results[:top_k]]
    return top_docs
