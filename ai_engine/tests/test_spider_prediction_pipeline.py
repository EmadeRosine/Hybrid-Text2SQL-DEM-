import json
import tempfile
import unittest
from pathlib import Path

from ai_engine.app.evaluation.prediction_runner import (
    PredictionRecord,
    SpiderPredictionRunner,
)
from ai_engine.app.evaluation.spider_dev_loader import SpiderDevLoader


class TestSpiderDevLoader(unittest.TestCase):
    def _write_sample_dev(self, path: Path) -> None:
        data = [
            {"db_id": "concert_singer", "question": "How many singers?", "query": "SELECT count(*) FROM singer"},
            {"db_id": "pets_1", "question": "List pet names.", "query": "SELECT PetName FROM Pets"},
            {"db_id": "concert_singer", "question": "Oldest singer age?", "query": "SELECT max(age) FROM singer"},
            {"db_id": "car_1", "question": "Count cars.", "query": "SELECT count(*) FROM cars_data"},
        ]
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_deterministic_sampling_and_source_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev_path = Path(tmp) / "dev.json"
            self._write_sample_dev(dev_path)

            loader = SpiderDevLoader(dev_path)
            sample_a = loader.load(max_samples=2, seed=42)
            sample_b = loader.load(max_samples=2, seed=42)

            self.assertEqual(sample_a, sample_b)
            self.assertEqual(len(sample_a), 2)
            self.assertTrue(sample_a[0].example_id.startswith("spider_dev_"))
            self.assertIn(sample_a[0].source_index, {0, 1, 2, 3})

    def test_db_id_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev_path = Path(tmp) / "dev.json"
            self._write_sample_dev(dev_path)

            loader = SpiderDevLoader(dev_path)
            filtered = loader.load(db_ids=["concert_singer"])
            self.assertEqual(len(filtered), 2)
            self.assertTrue(all(ex.db_id == "concert_singer" for ex in filtered))
            self.assertEqual([ex.source_index for ex in filtered], [0, 2])


class TestSpiderPredictionRunner(unittest.TestCase):
    def test_runner_preserves_repair_fields_and_isolates_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev_path = Path(tmp) / "dev.json"
            out_path = Path(tmp) / "preds.jsonl"
            dev_path.write_text(
                json.dumps(
                    [
                        {"db_id": "db1", "question": "q1", "query": "SELECT 1"},
                        {"db_id": "db2", "question": "q2", "query": "SELECT 2"},
                        {"db_id": "db3", "question": "q3", "query": "SELECT 3"},
                    ]
                ),
                encoding="utf-8",
            )

            examples = SpiderDevLoader(dev_path).load()

            def fake_pipeline(ex):
                if ex.db_id == "db1":
                    return "SELECT 1"
                if ex.db_id == "db2":
                    raise RuntimeError("simulated timeout")
                return {
                    "pre_repair_sql": "SELEC 3",
                    "repaired_sql": "SELECT 3",
                    "predicted_sql": "SELECT 3",
                    "repair_attempted": True,
                    "repair_success": True,
                    "metadata": {"model": "mock"},
                }

            runner = SpiderPredictionRunner(fake_pipeline)
            records = runner.run(examples, output_jsonl_path=out_path)

            self.assertEqual(len(records), 3)
            self.assertEqual(records[0].predicted_sql, "SELECT 1")
            self.assertIsNone(records[0].generation_error)

            self.assertEqual(records[1].predicted_sql, "")
            self.assertIn("RuntimeError: simulated timeout", records[1].generation_error)

            self.assertEqual(records[2].pre_repair_sql, "SELEC 3")
            self.assertEqual(records[2].repaired_sql, "SELECT 3")
            self.assertEqual(records[2].predicted_sql, "SELECT 3")
            self.assertTrue(records[2].repair_attempted)
            self.assertTrue(records[2].repair_success)

            reloaded = SpiderPredictionRunner.load_jsonl(out_path)
            self.assertEqual(len(reloaded), 3)
            self.assertIsInstance(reloaded[0], PredictionRecord)
            self.assertEqual(reloaded[2].metadata["model"], "mock")


if __name__ == "__main__":
    unittest.main()