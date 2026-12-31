import unittest

from fastapi.testclient import TestClient

from ai_engine.app.api.main import create_app


class TestHybridTextToSQLAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app(
            local_fn=lambda q, db: f"SELECT * FROM {db} -- local",
            cloud_fn=lambda q, db: f"SELECT * FROM {db} -- cloud",
        )
        self.client = TestClient(self.app)

    def test_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["router_ready"])
        self.assertTrue(body["cloud_configured"])

    def test_classify_simple(self) -> None:
        resp = self.client.post(
            "/classify",
            json={"question": "List all singer names."},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["complexity_level"], "simple")
        self.assertEqual(body["recommended_target"], "local")

    def test_query_routes_local_and_cloud(self) -> None:
        local_resp = self.client.post(
            "/query",
            json={"question": "List all singer names.", "db_id": "concert_singer"},
        )
        self.assertEqual(local_resp.status_code, 200)
        self.assertEqual(local_resp.json()["actual_target"], "local")

        cloud_resp = self.client.post(
            "/query",
            json={
                "question": "For each department, find the average salary of employees who do not have a bonus.",
                "db_id": "company",
                "linked_tables": ["department", "employee", "bonus"],
            },
        )
        self.assertEqual(cloud_resp.status_code, 200)
        self.assertEqual(cloud_resp.json()["actual_target"], "cloud")

    def test_invalid_force_target(self) -> None:
        resp = self.client.post(
            "/query",
            json={
                "question": "List all singers.",
                "db_id": "concert_singer",
                "force_target": "edge_invalid",
            },
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()