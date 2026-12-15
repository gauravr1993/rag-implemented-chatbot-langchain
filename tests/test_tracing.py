from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langsmith import tracing_context

from src.generate_answer import generate_answer, prompt
from src.pipeline import build_query


def test_trace_ranks_latency_and_usage():
    docs = [Document(page_content=text) for text in ("Air quality", "Cooling")]
    tokens = dict(input_tokens=22, output_tokens=5, total_tokens=27)
    message = AIMessage(content="Cooling [Source 1]", usage_metadata=tokens,
                        response_metadata={"model_name": "fake"})
    chain = prompt | FakeMessagesListChatModel(responses=[message]) | StrOutputParser()
    query = build_query(RunnableLambda(lambda question: docs), Mock(), chain, generate_answer,
                        lambda model, candidates, question, top_k: candidates[::-1])
    with tracing_context(enabled=False):
        result = query("Temperature?", trace=True)
        assert "trace" not in query("Temperature?")
    trace = result["trace"]
    assert trace["token_usage"]["fake"]["total_tokens"] == 27
    assert [item["final_rank"] for item in trace["candidates"]] == [2, 1]
    assert trace["sources"][0]["content"] == "Cooling"
    assert trace["elapsed_ms"]["total"] >= trace["elapsed_ms"]["generation"]


def test_langsmith_stage_hierarchy():
    from langsmith import Client

    client = Mock(spec=Client)
    client.tracing_queue = None
    query = build_query(RunnableLambda(lambda question: []), Mock(), Mock(), generate_answer, Mock())
    with tracing_context(enabled=True, client=client):
        query("Temperature?")
    runs = {call.kwargs["name"]: call.kwargs for call in client.create_run.call_args_list}
    for name in ("Hybrid retrieval", "Rerank candidates", "Generate grounded answer"):
        assert runs[name]["parent_run_id"] == runs["Agribot query"]["id"]


def test_dense_trace_stages():
    import numpy as np
    from langsmith import Client
    from src.vector_store import DenseRetriever, Store

    store = Mock(spec=Store)
    store.encoder.encode.return_value = np.array([1., 0.])
    store.client = Mock()
    store.client.query_points.return_value.points = [
        Mock(vector=[1., 0.], payload={"text": "Cooling"})
    ]
    for use_mmr in (True, False):
        client = Mock(spec=Client)
        client.tracing_queue = None
        with tracing_context(enabled=True, client=client):
            docs = DenseRetriever(store=store, use_mmr=use_mmr).invoke("Temperature?")
        assert docs[0].page_content == "Cooling"
        runs = {call.kwargs["name"]: call.kwargs for call in client.create_run.call_args_list}
        assert ("MMR selection" in runs) == use_mmr
        for name in ["Query embedding", "Qdrant search"] + (["MMR selection"] if use_mmr else []):
            assert runs[name]["parent_run_id"] == runs["DenseRetriever"]["id"]
