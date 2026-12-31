import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.validation import SQLValidator


class SQLValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "university.sqlite"
        connection = sqlite3.connect(self.db_path)
        connection.executescript("""
            CREATE TABLE department (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE student (id INTEGER PRIMARY KEY, name TEXT, department_id INTEGER,
                FOREIGN KEY(department_id) REFERENCES department(id));
            INSERT INTO department VALUES (1, 'Computing');
            INSERT INTO student VALUES (1, 'Ada', 1);
        """)
        connection.commit()
        connection.close()
        self.validator = SQLValidator()

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_select(self):
        result = self.validator.validate("SELECT name FROM student", self.db_path)
        self.assertTrue(result.is_valid)
        self.assertTrue(result.syntax_valid)
        self.assertTrue(result.schema_valid)
        self.assertTrue(result.is_read_only)

    def test_valid_join_and_aggregation(self):
        sql = ("SELECT d.name, COUNT(s.id) FROM department d "
               "JOIN student s ON s.department_id = d.id GROUP BY d.id")
        self.assertTrue(self.validator.validate(sql, self.db_path).is_valid)

    def test_valid_cte(self):
        sql = "WITH enrolled AS (SELECT name FROM student) SELECT name FROM enrolled"
        self.assertTrue(self.validator.validate(sql, self.db_path).is_valid)

    def test_leading_sql_comment_is_allowed(self):
        self.assertTrue(self.validator.validate("-- list students\nSELECT name FROM student", self.db_path).is_valid)

    def test_empty_query_rejected(self):
        result = self.validator.validate("  ", self.db_path)
        self.assertFalse(result.is_valid)
        self.assertIn("empty", result.errors[0].lower())

    def test_insert_rejected(self):
        result = self.validator.validate("INSERT INTO student(name) VALUES ('X')", self.db_path)
        self.assertFalse(result.is_valid)
        self.assertFalse(result.is_read_only)

    def test_update_hidden_in_cte_is_rejected(self):
        sql = "WITH changed AS (UPDATE student SET name='X' RETURNING id) SELECT id FROM changed"
        result = self.validator.validate(sql, self.db_path)
        self.assertFalse(result.is_valid)

    def test_drop_rejected(self):
        self.assertFalse(self.validator.validate("DROP TABLE student", self.db_path).is_valid)

    def test_multiple_statements_rejected(self):
        result = self.validator.validate("SELECT name FROM student; DELETE FROM student", self.db_path)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("multiple" in e.lower() for e in result.errors))

    def test_unknown_table_rejected(self):
        result = self.validator.validate("SELECT * FROM lecturer", self.db_path)
        self.assertFalse(result.is_valid)
        self.assertFalse(result.schema_valid)

    def test_unknown_column_rejected(self):
        result = self.validator.validate("SELECT email FROM student", self.db_path)
        self.assertFalse(result.is_valid)
        self.assertFalse(result.schema_valid)

    def test_syntax_error_rejected(self):
        result = self.validator.validate("SELECT name FROM student WHERE", self.db_path)
        self.assertFalse(result.is_valid)
        self.assertFalse(result.syntax_valid)

    def test_missing_database_reported(self):
        result = self.validator.validate("SELECT 1", self.db_path.parent / "missing.sqlite")
        self.assertFalse(result.is_valid)
        self.assertIn("does not exist", result.errors[0])

    def test_markdown_fence_rejected(self):
        result = self.validator.validate("```sql\nSELECT name FROM student\n```", self.db_path)
        self.assertFalse(result.is_valid)

    def test_result_serializes_to_dict(self):
        result = self.validator.validate("SELECT name FROM student", self.db_path)
        self.assertEqual(result.to_dict()["is_valid"], True)
        self.assertIn("errors", result.to_dict())

    def test_database_is_not_modified(self):
        before = self.db_path.read_bytes()
        self.validator.validate("SELECT name FROM student", self.db_path)
        after = self.db_path.read_bytes()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
