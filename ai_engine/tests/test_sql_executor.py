from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from app.execution import SQLExecutionResult, SQLExecutor


class SQLExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db_dir = self.root / "university"
        self.db_dir.mkdir()
        self.db_path = self.db_dir / "university.sqlite"

        # Explicitly close the SQLite connection on all platforms.
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                cursor = connection.executescript(
                    """
                    CREATE TABLE student(id INTEGER PRIMARY KEY, name TEXT, department TEXT);
                    INSERT INTO student(name, department) VALUES
                        ('Ama', 'Computer Science'),
                        ('John', 'Software Engineering'),
                        ('Mia', 'Computer Science');
                    CREATE TABLE course(id INTEGER PRIMARY KEY, title TEXT);
                    INSERT INTO course(title) VALUES ('Databases'), ('Networks');
                    """
                )
                cursor.close()

        self.executor = SQLExecutor(
            self.root,
            max_rows=2,
            timeout_seconds=2.0
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_select_returns_columns_rows_and_timing(self):
        result = self.executor.execute(
            "SELECT name, department FROM student ORDER BY id", "university"
        )
        self.assertTrue(result.success)
        self.assertEqual(result.columns, ["name", "department"])
        self.assertEqual(result.rows, [("Ama", "Computer Science"),
                                       ("John", "Software Engineering")])
        self.assertEqual(result.row_count, 2)
        self.assertTrue(result.truncated)
        self.assertGreaterEqual(result.execution_seconds, 0)

    def test_join_and_aggregate_execute(self):
        result = self.executor.execute(
            "SELECT department, COUNT(*) AS total FROM student GROUP BY department ORDER BY department",
            "university",
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.rows[0], ("Computer Science", 2))

    def test_empty_result(self):
        result = self.executor.execute("SELECT name FROM student WHERE id < 0", "university")
        self.assertTrue(result.success)
        self.assertEqual(result.columns, ["name"])
        self.assertEqual(result.rows, [])
        self.assertFalse(result.truncated)

    def test_row_limit_marks_truncation(self):
        result = self.executor.execute("SELECT id FROM student ORDER BY id", "university")
        self.assertTrue(result.success)
        self.assertEqual(result.row_count, 2)
        self.assertTrue(result.truncated)

    def test_missing_database_is_structured_error(self):
        result = self.executor.execute("SELECT 1", "missing_db")
        self.assertFalse(result.success)
        self.assertIn("not found", result.error.lower())

    def test_invalid_sql_is_not_executed(self):
        result = self.executor.execute("SELECT missing_column FROM student", "university")
        self.assertFalse(result.success)
        self.assertIn("validation failed", result.error.lower())

    def test_write_query_is_rejected(self):
        before = self._student_count()
        result = self.executor.execute("DELETE FROM student", "university")
        self.assertFalse(result.success)
        self.assertEqual(self._student_count(), before)

    def test_ddl_is_rejected(self):
        result = self.executor.execute(
            "CREATE TABLE hacked(id INTEGER)",
            "university"
        )
        self.assertFalse(result.success)

        with closing(sqlite3.connect(self.db_path)) as connection:
            cursor = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            names = [row[0] for row in cursor.fetchall()]
            cursor.close()

        self.assertNotIn("hacked", names)

    def test_multiple_statements_are_rejected(self):
        result = self.executor.execute(
            "SELECT name FROM student; DELETE FROM student", "university"
        )
        self.assertFalse(result.success)
        self.assertEqual(self._student_count(), 3)

    def test_db_id_traversal_is_rejected(self):
        result = self.executor.execute("SELECT 1", "../university")
        self.assertFalse(result.success)
        self.assertIn("invalid db_id", result.error.lower())

    def test_to_dict_serializes_rows_as_lists(self):
        result = self.executor.execute("SELECT id FROM student ORDER BY id", "university")
        payload = result.to_dict()
        self.assertIsInstance(payload["rows"], list)
        self.assertIsInstance(payload["rows"][0], list)
        self.assertEqual(payload["db_id"], "university")

    def test_constructor_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            SQLExecutor(self.root, max_rows=0)
        with self.assertRaises(ValueError):
            SQLExecutor(self.root, timeout_seconds=0)
        with self.assertRaises(ValueError):
            SQLExecutor(self.root, progress_steps=0)

    def test_database_is_not_modified_by_select(self):
        before = self.db_path.read_bytes()
        result = self.executor.execute("SELECT * FROM student", "university")
        after = self.db_path.read_bytes()
        self.assertTrue(result.success)
        self.assertEqual(before, after)

    def _student_count(self):
        with closing(sqlite3.connect(self.db_path)) as connection:
            cursor = connection.execute(
                "SELECT COUNT(*) FROM student"
            )
            try:
                return cursor.fetchone()[0]
            finally:
                cursor.close()


if __name__ == "__main__":
    unittest.main()
