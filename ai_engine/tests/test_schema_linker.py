import unittest
from app.schema.schema_linker import SchemaLinker, add_foreign_key_neighbors, closest_name, tokenize

SCHEMA = {
    "tables": {
        "students": {"columns": [
            {"name": "student_id", "type": "INTEGER"},
            {"name": "first_name", "type": "TEXT"},
            {"name": "department_id", "type": "INTEGER"},
        ]},
        "departments": {"columns": [
            {"name": "department_id", "type": "INTEGER"},
            {"name": "department_name", "type": "TEXT"},
        ]},
    },
    "foreign_keys": [{"from_table": "students", "from_column": "department_id",
                      "to_table": "departments", "to_column": "department_id"}],
}

class SchemaLinkerTests(unittest.TestCase):
    def test_tokenization_matches_expected_pattern(self):
        self.assertEqual(tokenize("Show all students in Level 200"), ["students", "level", "200"])

    def test_lexical_finds_student_table_and_columns(self):
        tables, columns = SchemaLinker.lexical("Show student first name", SCHEMA)
        self.assertIn("students", tables)
        self.assertIn("first_name", columns["students"])

    def test_foreign_key_neighbors_added(self):
        tables, columns = SchemaLinker.lexical("Show student first name", SCHEMA)
        self.assertIn("departments", tables)
        self.assertIn("department_id", columns["students"])
        self.assertIn("department_id", columns["departments"])

    def test_no_evidence_uses_original_broad_fallback(self):
        tables, _ = SchemaLinker.lexical("find the records", SCHEMA, top_tables=1)
        self.assertGreaterEqual(len(tables), 1)

    def test_embedding_requires_embedder(self):
        with self.assertRaises(RuntimeError):
            SchemaLinker().embedding("demo", "question", SCHEMA)

    def test_closest_name(self):
        self.assertEqual(closest_name("studentid", ["student_id"]), "student_id")

if __name__ == "__main__":
    unittest.main()
