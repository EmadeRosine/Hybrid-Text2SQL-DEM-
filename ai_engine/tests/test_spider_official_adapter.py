import tempfile
import unittest
from pathlib import Path

from ai_engine.app.evaluation.spider_official_adapter import SpiderDatabasePathResolver


class SpiderDatabasePathResolverTests(unittest.TestCase):
    def test_resolves_standard_spider_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db_dir = root / "concert_singer"
            db_dir.mkdir()
            db_file = db_dir / "concert_singer.sqlite"
            db_file.touch()
            resolver = SpiderDatabasePathResolver(root)
            self.assertEqual(Path(resolver("concert_singer")), db_file.resolve())

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            resolver = SpiderDatabasePathResolver(temp)
            with self.assertRaises((ValueError, FileNotFoundError)):
                resolver("../outside")

    def test_reports_missing_database(self):
        with tempfile.TemporaryDirectory() as temp:
            resolver = SpiderDatabasePathResolver(temp)
            with self.assertRaises(FileNotFoundError):
                resolver("missing_db")


if __name__ == "__main__":
    unittest.main()
