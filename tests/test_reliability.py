from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import RateLimitError
from langsmith import tracing_context

from src.main import app
from src.reliability import ReliableChatGroq


@pytest.fixture
def model():
    with tracing_context(enabled=False), patch("src.reliability.time.sleep") as sleep:
        handler = Mock()
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            llm = ReliableChatGroq(model="test", api_key="test", timeout=15, max_retries=0,
                                   http_client=client)
            yield llm, handler, sleep


def failure(status, message="private provider details", delay=None):
    headers = {"Retry-After": delay} if delay else {}
    return httpx.Response(status, headers=headers, json={"error": {"message": message}})


def test_recovery(model):
    llm, handler, sleep = model
    handler.side_effect = [
        failure(503), failure(429, delay="2"),
        httpx.Response(200, json={"id": "test", "model": "test", "created": 1,
            "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Recovered"}}]})]
    assert llm.invoke("Question").content == "Recovered"
    assert handler.call_count == 3
    assert 0.25 <= sleep.call_args_list[0].args[0] <= 0.5
    assert sleep.call_args_list[1].args == (2,)
    assert handler.call_args.args[0].extensions["timeout"]["read"] == 15


def test_daily_limit_stops_immediately(model):
    llm, handler, sleep = model
    handler.return_value = failure(429, "Limit reached on tokens per day")
    with pytest.raises(RateLimitError):
        llm.invoke("Question")
    sleep.assert_not_called()
    assert handler.call_count == 1


@pytest.mark.parametrize("problem,status,attempts", [
    (httpx.ReadTimeout("private"), 504, 3),
    (httpx.ConnectError("private"), 503, 3),
    (failure(503), 503, 3),
    (failure(429, delay="30"), 429, 1),
    (failure(429), 429, 3),
    (failure(401), 502, 1),
    (failure(400), 502, 1),
])
def test_api_failure(model, problem, status, attempts):
    llm, handler, sleep = model
    handler.side_effect = [problem] * attempts
    with patch("src.main.run_pipeline", return_value=llm.invoke), TestClient(app) as client:
        response = client.post("/chat/", json={"query": "Question"})
    assert response.status_code == status
    assert "private" not in response.text
    assert handler.call_count == attempts
    assert sleep.call_count == attempts - 1
    if attempts == 3:
        assert 0.5 <= sleep.call_args_list[1].args[0] <= 1
    if status == 429 and attempts == 1:
        assert response.headers["Retry-After"] == "30"


def test_internal_error_is_sanitized():
    with patch("src.main.run_pipeline", return_value=Mock(side_effect=RuntimeError("private"))):
        with TestClient(app) as client:
            assert client.post("/chat/", json={"query": ""}).status_code == 422
            response = client.post("/chat/", json={"query": "Question"})
            assert response.status_code == 500
            assert "private" not in response.text
