import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.preprocessing.text_processor import normalize_question, preprocess_question, tokenize
from app.schema.schema_extractor import SQLiteSchemaExtractor


class TextProcessorTests(unittest.TestCase):
    def test_normalize_question_whitespace(self):
        self.assertEqual(normalize_question("  Show   all\nstudents "), "Show all students")

    def test_tokenize_preserves_numeric_and_identifier_tokens(self):
        self.assertEqual(tokenize("Show students in Level_200 above 3.5"), ["students", "level_200", "above", "3.5"])

    def test_preprocess_returns_expected_fields(self):
        result = preprocess_question("List all students")
        self.assertEqual(result["normalized"], "List all students")
        self.assertEqual(result["tokens"], ["students"])


class SQLiteSchemaExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        db_dir = self.root / "university"
        db_dir.mkdir()
        db_path = db_dir / "university.sqlite"
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("CREATE TABLE department (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        connection.execute(
            "CREATE TABLE student (id INTEGER PRIMARY KEY, name TEXT, department_id INTEGER, "
            "FOREIGN KEY(department_id) REFERENCES department(id))"
        )
        connection.commit()
        connection.close()
        self.extractor = SQLiteSchemaExtractor(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_extracts_tables_columns_primary_and_foreign_keys(self):
        schema = self.extractor.load("university")
        self.assertIn("student", schema["tables"])
        student_columns = schema["tables"]["student"]["columns"]
        self.assertTrue(next(c for c in student_columns if c["name"] == "id")["primary_key"])
        self.assertEqual(schema["foreign_keys"][0]["from_table"], "student")
        self.assertEqual(schema["foreign_keys"][0]["to_table"], "department")

    def test_schema_serialization_and_descriptors(self):
        schema = self.extractor.load("university")
        text = self.extractor.all_schema_text(schema)
        self.assertIn("Table student:", text)
        self.assertIn("student.department_id -> department.id", text)
        descriptors, keys = self.extractor.descriptors(schema)
        self.assertTrue(descriptors)
        self.assertEqual(len(descriptors), len(keys))

    def test_missing_database_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            self.extractor.load("missing_db")


if __name__ == "__main__":
    unittest.main()
