import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.repair import SQLRepairer
from app.validation import SQLValidator


class FakeModel:
    def __init__(self, output):
        self.output = output
        self.prompts = []
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return self.output


class FakeMetadataModel(FakeModel):
    def generate_with_metadata(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return {"text": self.output, "model_id": "fake-qwen", "inference_seconds": 0.2}


class SQLRepairerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "university.sqlite"
        con = sqlite3.connect(self.db_path)
        con.executescript("""
            CREATE TABLE department (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE student (id INTEGER PRIMARY KEY, name TEXT, department_id INTEGER);
            INSERT INTO department VALUES (1, 'Computing');
            INSERT INTO student VALUES (1, 'Ada', 1);
        """)
        con.commit(); con.close()
        self.schema = "department(id, name)\nstudent(id, name, department_id)"
        self.question = "List student names."
        self.validator = SQLValidator()

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_repair_succeeds(self):
        model = FakeModel("SELECT name FROM student")
        repairer = SQLRepairer(model, self.validator)
        result = repairer.repair(self.question, self.schema, "SELECT email FROM student",
                                 ["no such column: email"], self.db_path)
        self.assertTrue(result.success)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.repaired_sql, "SELECT name FROM student")
        self.assertEqual(model.calls, 1)

    def test_fenced_sql_is_extracted(self):
        model = FakeModel("```sql\nSELECT name FROM student\n```")
        result = SQLRepairer(model).repair(self.question, self.schema, "bad sql",
                                           ["syntax error"], self.db_path)
        self.assertTrue(result.success)
        self.assertEqual(result.repaired_sql, "SELECT name FROM student")

    def test_metadata_generation_is_preserved(self):
        model = FakeMetadataModel("SELECT name FROM student")
        result = SQLRepairer(model).repair(self.question, self.schema, "bad",
                                           ["syntax error"], self.db_path)
        self.assertEqual(result.model_metadata["model_id"], "fake-qwen")

    def test_invalid_repair_returns_validation_errors(self):
        model = FakeModel("SELECT email FROM student")
        result = SQLRepairer(model).repair(self.question, self.schema, "SELECT email FROM student",
                                           ["no such column: email"], self.db_path)
        self.assertFalse(result.success)
        self.assertTrue(result.final_errors)
        self.assertEqual(result.attempts, 1)

    def test_write_query_repair_is_rejected(self):
        model = FakeModel("DELETE FROM student")
        result = SQLRepairer(model).repair(self.question, self.schema, "bad",
                                           ["syntax error"], self.db_path)
        self.assertFalse(result.success)
        self.assertIsNotNone(result.validation)

    def test_empty_model_output_fails_cleanly(self):
        result = SQLRepairer(FakeModel(" ")).repair(
            self.question, self.schema, "bad", ["syntax error"], self.db_path)
        self.assertFalse(result.success)
        self.assertIsNone(result.repaired_sql)
        self.assertIn("empty", result.final_errors[0].lower())

    def test_prompt_contains_question_schema_sql_and_errors(self):
        model = FakeModel("SELECT name FROM student")
        SQLRepairer(model).repair(self.question, self.schema, "SELECT email FROM student",
                                  ["no such column: email"], self.db_path)
        prompt = model.prompts[0]
        for value in (self.question, self.schema, "SELECT email FROM student", "no such column: email"):
            self.assertIn(value, prompt)

    def test_result_serializes(self):
        result = SQLRepairer(FakeModel("SELECT name FROM student")).repair(
            self.question, self.schema, "bad", ["syntax error"], self.db_path)
        data = result.to_dict()
        self.assertTrue(data["success"])
        self.assertEqual(data["attempts"], 1)

    def test_empty_required_inputs_rejected(self):
        repairer = SQLRepairer(FakeModel("SELECT name FROM student"))
        with self.assertRaises(ValueError):
            repairer.repair("", self.schema, "bad", ["error"], self.db_path)


if __name__ == "__main__":
    unittest.main()
