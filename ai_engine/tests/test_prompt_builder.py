import unittest
from app.prompting.prompt_builder import PromptBuilder, PromptConfig, format_schema


class PromptBuilderTests(unittest.TestCase):
    def setUp(self):
        self.schema = {
            "tables": {
                "student": {"columns": [
                    {"name": "id", "type": "INTEGER", "primary_key": True},
                    {"name": "name", "type": "TEXT", "primary_key": False},
                    {"name": "dept_id", "type": "INTEGER", "primary_key": False},
                ]},
                "department": {"columns": [
                    {"name": "id", "type": "INTEGER", "primary_key": True},
                    {"name": "title", "type": "TEXT", "primary_key": False},
                ]},
            },
            "foreign_keys": [{"from_table": "student", "from_column": "dept_id",
                              "to_table": "department", "to_column": "id"}],
        }
        self.builder = PromptBuilder()

    def test_full_schema_includes_types_and_relationships(self):
        text = format_schema(self.schema, "full")
        self.assertIn("student(id INTEGER PRIMARY KEY", text)
        self.assertIn("student.dept_id -> department.id", text)

    def test_compact_schema_includes_primary_key_marker(self):
        text = format_schema(self.schema, "compact")
        self.assertIn("id [PK]", text)
        self.assertNotIn("INTEGER", text)

    def test_linked_schema_limits_tables_and_relationships(self):
        text = format_schema(self.schema, "linked", ["student"], {"student": ["id", "name"]})
        self.assertIn("student(id INTEGER PRIMARY KEY, name TEXT)", text)
        self.assertNotIn("department(", text)
        self.assertNotIn("Foreign keys:", text)

    def test_linked_schema_keeps_fk_when_both_tables_selected(self):
        text = format_schema(self.schema, "linked", ["student", "department"],
                             {"student": ["dept_id"], "department": ["id"]})
        self.assertIn("student.dept_id -> department.id", text)

    def test_invalid_schema_mode_fails(self):
        with self.assertRaises(ValueError):
            format_schema(self.schema, "partial")

    def test_zero_shot_prompt_contains_original_rules_and_question(self):
        prompt = self.builder.build_zero_shot("List student names", "school", schema=self.schema)
        self.assertIn("You are a SQLite Text-to-SQL translator", prompt)
        self.assertIn("Do not add JOIN", prompt)
        self.assertIn("Question: List student names", prompt)
        self.assertTrue(prompt.endswith("SQL:"))

    def test_few_shot_prompt_formats_examples(self):
        examples = [{"question": "List department titles", "query": "SELECT title FROM department",
                     "source": "spider_training"}]
        prompt = self.builder.build_few_shot("List student names", "school", examples,
                                             schema=self.schema)
        self.assertIn("Retrieved examples:", prompt)
        self.assertIn("SELECT title FROM department", prompt)
        self.assertIn("Do not copy table names", prompt)

    def test_rejects_non_training_demonstrations(self):
        examples = [{"question": "Leak", "query": "SELECT id FROM student", "source": "dev"}]
        with self.assertRaises(ValueError):
            self.builder.build_few_shot("List students", "school", examples, schema=self.schema)

    def test_rejects_non_read_only_demonstration(self):
        examples = [{"question": "Change student", "query": "DELETE FROM student"}]
        with self.assertRaises(ValueError):
            self.builder.build_few_shot("List students", "school", examples, schema=self.schema)

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            self.builder.build("  ", "school", schema=self.schema)

    def test_custom_dialect_and_rules(self):
        config = PromptConfig(dialect="PostgreSQL", translation_rules=("Use LIMIT when requested.",))
        prompt = PromptBuilder(config).build("List students", "school", schema=self.schema)
        self.assertIn("PostgreSQL Text-to-SQL translator", prompt)
        self.assertIn("Use LIMIT when requested", prompt)


if __name__ == "__main__":
    unittest.main()
