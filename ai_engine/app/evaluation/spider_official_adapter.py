"""Adapter for the official Spider structural exact-match evaluator.

Expected Spider code directory contains evaluation.py and process_sql.py.
Expected Spider dataset directory contains tables.json and database/<db_id>/<db_id>.sqlite.
"""
from __future__ import annotations

import copy
import importlib
import sys
from pathlib import Path


class SpiderDatabasePathResolver:
    """Resolve Spider's canonical database layout safely."""
    def __init__(self, database_root):
        self.database_root = Path(database_root).expanduser().resolve()

    def __call__(self, db_id):
        if not isinstance(db_id, str) or not db_id.strip():
            raise ValueError("db_id must be a non-empty string")
        candidate = (self.database_root / db_id / f"{db_id}.sqlite").resolve()
        if self.database_root not in candidate.parents:
            raise ValueError(f"Invalid db_id path: {db_id!r}")
        if not candidate.is_file():
            raise FileNotFoundError(f"Spider database not found: {candidate}")
        return str(candidate)


class SpiderOfficialExactMatch:
    """Per-example wrapper around taoyds/spider's official evaluator code.

    It uses Spider's SQL parser, value normalization, foreign-key column
    normalization, and Evaluator.eval_exact_match. It does not use plain
    SQL string equality.
    """
    def __init__(self, spider_code_dir, tables_json):
        self.spider_code_dir = Path(spider_code_dir).expanduser().resolve()
        self.tables_json = Path(tables_json).expanduser().resolve()
        for required in ("evaluation.py", "process_sql.py"):
            if not (self.spider_code_dir / required).is_file():
                raise FileNotFoundError(
                    f"Missing {required} in Spider code directory: {self.spider_code_dir}"
                )
        if not self.tables_json.is_file():
            raise FileNotFoundError(f"Spider tables.json not found: {self.tables_json}")

        # Spider's evaluation.py imports process_sql as a top-level module.
        code_dir = str(self.spider_code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        importlib.invalidate_caches()
        self.process_sql = importlib.import_module("process_sql")
        self.spider_evaluation = importlib.import_module("evaluation")
        self.kmaps = self.spider_evaluation.build_foreign_key_map_from_json(
            str(self.tables_json)
        )
        self.evaluator = self.spider_evaluation.Evaluator()

    def compare(self, predicted_sql, gold_sql, example=None):
        if not predicted_sql or not gold_sql:
            return False
        if not isinstance(example, dict) or not example.get("db_id"):
            raise ValueError("Each example must include db_id for Spider EM")
        db_id = example["db_id"]
        if db_id not in self.kmaps:
            raise KeyError(f"db_id {db_id!r} is absent from Spider tables.json")
        db_path = (
            self.spider_code_dir.parent / "database" / db_id / f"{db_id}.sqlite"
        )
        # The database root can differ from the code directory; caller can
        # supply `database_path` in the example to override this default.
        if example.get("database_path"):
            db_path = Path(example["database_path"])
        if not db_path.is_file():
            raise FileNotFoundError(
                f"Database for Spider structural EM was not found: {db_path}. "
                "Pass database_path in each example or arrange Spider's "
                "standard database/<db_id>/<db_id>.sqlite layout."
            )

        schema = self.process_sql.Schema(self.process_sql.get_schema(str(db_path)))
        gold_parsed = self.process_sql.get_sql(schema, gold_sql)
        pred_parsed = self.process_sql.get_sql(schema, predicted_sql)

        # The official evaluator normalizes values and foreign-key-equivalent
        # columns before structural matching. Deep copies avoid mutating parser
        # outputs if a caller later inspects them.
        gold_parsed = copy.deepcopy(gold_parsed)
        pred_parsed = copy.deepcopy(pred_parsed)
        kmap = self.kmaps[db_id]

        gold_valid_cols = self.spider_evaluation.build_valid_col_units(
            gold_parsed["from"]["table_units"], schema
        )
        gold_parsed = self.spider_evaluation.rebuild_sql_val(gold_parsed)
        gold_parsed = self.spider_evaluation.rebuild_sql_col(
            gold_valid_cols, gold_parsed, kmap
        )

        pred_valid_cols = self.spider_evaluation.build_valid_col_units(
            pred_parsed["from"]["table_units"], schema
        )
        pred_parsed = self.spider_evaluation.rebuild_sql_val(pred_parsed)
        pred_parsed = self.spider_evaluation.rebuild_sql_col(
            pred_valid_cols, pred_parsed, kmap
        )
        return bool(self.evaluator.eval_exact_match(pred_parsed, gold_parsed))
