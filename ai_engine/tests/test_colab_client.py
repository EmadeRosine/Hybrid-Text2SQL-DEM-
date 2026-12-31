import unittest

from ai_engine.app.models.cloud.colab_client import ColabCloudClient


class _FakeResponse:
    def __init__(self, status_code: int, body: dict, text: str = "") -> None:
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self) -> dict:
        return self._body


class TestColabCloudClient(unittest.TestCase):
    def test_generate_success_and_headers(self) -> None:
        captured = {}

        def fake_post(url, json, headers, timeout):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            captured["timeout"] = timeout
            return _FakeResponse(
                200,
                {
                    "sql": "SELECT count(*) FROM singer",
                    "model_name": "Qwen/Qwen2.5-7B-Instruct",
                    "latency_seconds": 1.25,
                },
            )

        client = ColabCloudClient(
            "https://example.ngrok-free.app/",
            timeout_seconds=15.0,
            api_key="secret-token",
            post_fn=fake_post,
        )
        result = client("How many singers?", "concert_singer")

        self.assertEqual(captured["url"], "https://example.ngrok-free.app/generate")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer secret-token")
        self.assertEqual(captured["timeout"], 15.0)
        self.assertEqual(result["predicted_sql"], "SELECT count(*) FROM singer")
        self.assertEqual(result["metadata"]["provider"], "colab_cloud")
        self.assertEqual(result["metadata"]["model_name"], "Qwen/Qwen2.5-7B-Instruct")

    def test_http_error_raises_runtime_error(self) -> None:
        def fake_post(url, json, headers, timeout):
            return _FakeResponse(503, {}, text="Model warming up")

        client = ColabCloudClient("https://example.ngrok-free.app", post_fn=fake_post)
        with self.assertRaises(RuntimeError) as ctx:
            client("List all singers.", "concert_singer")
        self.assertIn("HTTP 503", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()