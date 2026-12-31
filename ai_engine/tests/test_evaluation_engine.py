import unittest
from ai_engine.app.evaluation import EvaluationEngine, EvaluationConfig
from ai_engine.app.evaluation.exact_match import normalize_sql
from ai_engine.app.evaluation.result_comparator import execution_results_match

class Result:
    def __init__(self, success, rows=None, error=None):
        self.success, self.rows, self.error = success, rows or [], error
        self.execution_seconds = 0.01

class FakeExecutor:
    def execute(self, sql, db_id):
        if "BROKEN" in sql:
            return Result(False, error="syntax error")
        return Result(True, [("incorrect",)] if "wrong" in sql.lower() else [(1,), (2,)])

class EvaluationTests(unittest.TestCase):
    def test_normalizer(self):
        self.assertEqual(normalize_sql(" SELECT  *  FROM T; "), "select * from t")

    def test_unordered_rows_compare_as_multisets(self):
        self.assertTrue(execution_results_match([(1,), (2,)], [(2,), (1,)]))
        self.assertFalse(execution_results_match([(1,), (1,)], [(1,)]))

    def test_order_by_preserves_order(self):
        self.assertFalse(execution_results_match([(2,), (1,)], [(1,), (2,)], "select x order by x desc", "select x order by x asc"))

    def test_metrics(self):
        engine = EvaluationEngine(FakeExecutor(), EvaluationConfig(model_name="test"))
        report = engine.evaluate([
            {"db_id":"db", "gold_sql":"SELECT 1", "predicted_sql":"SELECT 1",
             "repair_attempted":True, "repair_success":True, "generation_seconds":1},
            {"db_id":"db", "gold_sql":"SELECT 1", "predicted_sql":"BROKEN",
             "repair_attempted":True, "repair_success":False},
            {"db_id":"db", "gold_sql":"SELECT 1", "predicted_sql":"SELECT 1"},
        ])
        s = report["summary"]
        self.assertEqual(s["sample_count"], 3)
        self.assertAlmostEqual(s["exact_match_rate"], 2/3)
        self.assertAlmostEqual(s["valid_sql_rate"], 2/3)
        self.assertEqual(s["repair_attempt_count"], 2)
        self.assertAlmostEqual(s["repair_success_rate"], 0.5)

    def test_empty(self):
        s = EvaluationEngine(FakeExecutor()).evaluate([])["summary"]
        self.assertEqual(s["sample_count"], 0)
        self.assertIsNone(s["exact_match_rate"])
        self.assertIsNone(s["repair_success_rate"])

if __name__ == "__main__":
    unittest.main()
