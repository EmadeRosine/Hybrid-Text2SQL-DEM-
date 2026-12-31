import unittest
from app.retrieval.demonstration_retriever import DemonstrationRetriever, tokenize, sql_family

class TinyEmbedder:
    def encode(self, texts):
        # Deterministic test vectors; real embeddings are injected in experiments.
        return [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]

class DemonstrationRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"question": "How many students are enrolled?", "query": "SELECT COUNT(*) FROM student", "db_id": "school"},
            {"question": "List student names", "query": "SELECT name FROM student", "db_id": "school"},
            {"question": "Show courses for each student", "query": "SELECT student.name, course.title FROM student JOIN course ON student.id = course.student_id", "db_id": "school"},
            {"question": "Find the highest salary", "query": "SELECT MAX(salary) FROM staff", "db_id": "company"},
        ]

    def test_original_tokenization_rule(self):
        self.assertEqual(tokenize("Show students above 20"), ["students", "above", "20"])

    def test_sql_family(self):
        self.assertIn("aggregation", sql_family("SELECT COUNT(*) FROM student"))

    def test_lexical_retrieval_returns_requested_count(self):
        retriever = DemonstrationRetriever(self.rows)
        found = retriever.lexical("How many learners are registered?", db_id="other", k=2)
        self.assertEqual(len(found), 2)
        self.assertTrue(all("query" in row for row in found))

    def test_exact_same_question_is_excluded_for_same_database(self):
        retriever = DemonstrationRetriever(self.rows)
        found = retriever.lexical("How many students are enrolled?", db_id="school", k=4)
        self.assertFalse(any(row["question"] == "How many students are enrolled?" for row in found))

    def test_same_question_in_different_database_is_not_excluded(self):
        retriever = DemonstrationRetriever(self.rows)
        found = retriever.lexical("How many students are enrolled?", db_id="another_db", k=4)
        self.assertTrue(any(row["question"] == "How many students are enrolled?" for row in found))

    def test_embedding_retrieval(self):
        retriever = DemonstrationRetriever(self.rows, embedder=TinyEmbedder())
        found = retriever.embedding("List all learners", db_id="other", k=2)
        self.assertEqual(len(found), 2)
        self.assertIn("retrieval_rerank_score", found[0])

    def test_embedding_mode_requires_embedder(self):
        retriever = DemonstrationRetriever(self.rows)
        with self.assertRaises(RuntimeError):
            retriever.embedding("List students")

    def test_empty_pool(self):
        retriever = DemonstrationRetriever([])
        self.assertEqual(retriever.lexical("List students"), [])

if __name__ == "__main__":
    unittest.main()
