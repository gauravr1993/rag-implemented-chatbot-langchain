from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.main import app


class ChatEndpointTests(TestCase):
    def test_health_does_not_call_model(self):
        pipeline = Mock()
        with patch("src.main.run_pipeline", return_value=pipeline), TestClient(app) as client:
            assert client.get("/health").json() == {"status": "ready"}
            pipeline.assert_not_called()

    def test_chat_reuses_pipeline_across_requests(self):
        pipeline = Mock(return_value={
            "answer": "Example answer [Source 1].",
            "sources": [{"excerpt": "Example source passage."}],
        })

        with patch("src.main.run_pipeline", return_value=pipeline) as initialize:
            with TestClient(app) as client:
                for query in ("First question", "Second question"):
                    response = client.post("/chat/", json={"query": query})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), {
                        "response": "Example answer [Source 1].",
                        "sources": ["Example source passage."],
                    })

            initialize.assert_called_once_with()

        self.assertEqual(
            [call.args for call in pipeline.call_args_list],
            [("First question",), ("Second question",)],
        )
