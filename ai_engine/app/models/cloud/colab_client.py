from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import httpx


class ColabCloudClient:
    """
    Lightweight HTTP client for a remote Text-to-SQL model hosted on Google Colab
    (or any compatible FastAPI inference endpoint).

    Matches the `(question, db_id) -> dict` callback signature expected by
    `HybridQueryRouter`.
    """

    def __init__(
        self,
        endpoint_url: str,
        *,
        timeout_seconds: float = 30.0,
        api_key: Optional[str] = None,
        post_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        cleaned = (endpoint_url or "").strip().rstrip("/")
        if not cleaned:
            raise ValueError("endpoint_url must be a non-empty URL.")
        self.endpoint_url = cleaned
        self.timeout_seconds = float(timeout_seconds)
        self.api_key = api_key
        self._post_fn = post_fn

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def generate(
        self,
        question: str,
        db_id: str,
        *,
        schema_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "question": question,
            "db_id": db_id,
        }
        if schema_text is not None:
            payload["schema"] = schema_text

        url = f"{self.endpoint_url}/generate"
        if self._post_fn is not None:
            response = self._post_fn(
                url,
                json=payload,
                headers=self._headers(),
                timeout=self.timeout_seconds,
            )
        else:
            response = httpx.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=self.timeout_seconds,
            )

        if response.status_code >= 400:
            raise RuntimeError(
                f"Cloud endpoint returned HTTP {response.status_code}: {response.text}"
            )

        data = response.json()
        sql = str(
            data.get("sql")
            or data.get("predicted_sql")
            or data.get("generated_sql")
            or ""
        ).strip()

        return {
            "predicted_sql": sql,
            "metadata": {
                "provider": "colab_cloud",
                "endpoint": self.endpoint_url,
                "model_name": data.get("model_name"),
                "remote_latency_seconds": data.get("latency_seconds"),
            },
        }

    def __call__(self, question: str, db_id: str) -> Dict[str, Any]:
        """Allow direct use as `cloud_fn` in HybridQueryRouter."""
        return self.generate(question, db_id)