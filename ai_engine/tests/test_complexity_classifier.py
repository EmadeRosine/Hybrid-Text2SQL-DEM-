import unittest

from ai_engine.app.routing.complexity_classifier import QueryComplexityClassifier


class TestQueryComplexityClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = QueryComplexityClassifier(
            medium_threshold=2,
            complex_threshold=4,
            route_medium_to_cloud=False,
        )

    def test_simple_query_routes_local(self) -> None:
        res = self.classifier.classify("List all singer names.")
        self.assertEqual(res.complexity_level, "simple")
        self.assertEqual(res.recommended_target, "local")
        self.assertEqual(res.complexity_score, 0)

    def test_medium_query_with_aggregation_and_filter(self) -> None:
        res = self.classifier.classify(
            "How many singers are older than 30?"
        )
        self.assertIn("aggregation", res.signals)
        self.assertIn("comparison_filter", res.signals)
        self.assertEqual(res.complexity_level, "medium")
        self.assertEqual(res.recommended_target, "local")

    def test_complex_query_routes_cloud(self) -> None:
        res = self.classifier.classify(
            "For each department, find the average salary of employees who do not have a bonus.",
            linked_tables=["department", "employee", "bonus"],
        )
        self.assertEqual(res.complexity_level, "complex")
        self.assertEqual(res.recommended_target, "cloud")
        self.assertIn("multi_table_join", res.signals)
        self.assertIn("negation_exclusion", res.signals)

    def test_route_medium_to_cloud_flag(self) -> None:
        strict_classifier = QueryComplexityClassifier(route_medium_to_cloud=True)
        res = strict_classifier.classify("How many singers are older than 30?")
        self.assertEqual(res.complexity_level, "medium")
        self.assertEqual(res.recommended_target, "cloud")


if __name__ == "__main__":
    unittest.main()