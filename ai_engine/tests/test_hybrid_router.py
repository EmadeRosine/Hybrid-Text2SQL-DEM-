import unittest

from ai_engine.app.routing.hybrid_router import HybridQueryRouter


class TestHybridQueryRouter(unittest.TestCase):
    def test_simple_query_uses_local(self) -> None:
        router = HybridQueryRouter(
            local_fn=lambda q, db: "SELECT name FROM singer",
            cloud_fn=lambda q, db: "SELECT * FROM singer",
        )
        res = router.route("List all singer names.", "concert_singer")
        self.assertEqual(res.selected_target, "local")
        self.assertEqual(res.actual_target, "local")
        self.assertFalse(res.fallback_used)
        self.assertEqual(res.sql, "SELECT name FROM singer")

    def test_complex_query_uses_cloud(self) -> None:
        router = HybridQueryRouter(
            local_fn=lambda q, db: "SELECT 1",
            cloud_fn=lambda q, db: {"predicted_sql": "SELECT dept, avg(salary) FROM emp GROUP BY dept"},
        )
        res = router.route(
            "For each department, find the average salary of employees who do not have a bonus.",
            "company",
            linked_tables=["department", "employee", "bonus"],
        )
        self.assertEqual(res.selected_target, "cloud")
        self.assertEqual(res.actual_target, "cloud")
        self.assertFalse(res.fallback_used)
        self.assertIn("GROUP BY", res.sql)

    def test_local_failure_falls_back_to_cloud(self) -> None:
        def failing_local(q, db):
            raise RuntimeError("OOM")

        router = HybridQueryRouter(
            local_fn=failing_local,
            cloud_fn=lambda q, db: "SELECT count(*) FROM singer",
            enable_cloud_fallback=True,
        )
        res = router.route("List all singer names.", "concert_singer")
        self.assertEqual(res.selected_target, "local")
        self.assertEqual(res.actual_target, "cloud")
        self.assertTrue(res.fallback_used)
        self.assertIn("local_error:RuntimeError", res.fallback_reason or "")
        self.assertEqual(res.sql, "SELECT count(*) FROM singer")

    def test_cloud_unavailable_falls_back_to_local(self) -> None:
        router = HybridQueryRouter(
            local_fn=lambda q, db: "SELECT name FROM singer",
            cloud_fn=None,
            cloud_available=False,
        )
        res = router.route(
            "For each department, find the average salary of employees who do not have a bonus.",
            "company",
            linked_tables=["department", "employee", "bonus"],
        )
        self.assertEqual(res.selected_target, "cloud")
        self.assertEqual(res.actual_target, "local")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.fallback_reason, "cloud_unavailable")


if __name__ == "__main__":
    unittest.main()