from dataclasses import dataclass
from datetime import datetime, timezone
import time
from .exact_match import ExactMatchEvaluator
from .result_comparator import execution_results_match

@dataclass
class EvaluationConfig:
    experiment_name: str = "hybrid_text2sql"
    split: str = "dev"
    model_name: str = "unspecified"
    max_samples: int = None
    sample_seed: int = None
    execution_timeout_seconds: float = None
    max_rows: int = None
    dataset_name: str = "Spider"
    metadata: dict = None

class EvaluationEngine:
    """Evaluate generated predictions using SQLExecutor.execute(sql, db_id)."""
    def __init__(self, sql_executor, config=None, spider_matcher=None,
                 validator=None, database_path_resolver=None):
        self.executor = sql_executor
        self.config = config or EvaluationConfig()
        self.matcher = ExactMatchEvaluator(spider_matcher)
        self.validator = validator
        self.database_path_resolver = database_path_resolver

    @staticmethod
    def _get(obj, key, default=None):
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    def _validate(self, sql, db_id, execution):
        if not sql.strip():
            return False, "empty_prediction"
        if self.validator is not None and self.database_path_resolver is not None:
            try:
                result = self.validator.validate(sql, self.database_path_resolver(db_id))
                return bool(self._get(result, "is_valid", False)), "sql_validator"
            except Exception as exc:
                return False, f"validator_error: {exc}"
        return bool(self._get(execution, "success", False)), "executor_success_proxy"

    @staticmethod
    def _mean(values):
        values = [float(v) for v in values if v is not None]
        return sum(values) / len(values) if values else None

    def evaluate(self, examples):
        started = time.perf_counter()
        records = []
        for i, ex in enumerate(examples):
            if self.config.max_samples is not None and i >= self.config.max_samples:
                break
            pred, gold, db = ex.get("predicted_sql") or "", ex.get("gold_sql") or "", ex["db_id"]
            r = {
                "example_id": ex.get("example_id", i), "db_id": db,
                "question": ex.get("question", ""), "gold_sql": gold,
                "predicted_sql": pred, "pre_repair_sql": ex.get("pre_repair_sql"),
                "repaired_sql": ex.get("repaired_sql"),
                "generation_seconds": ex.get("generation_seconds"),
                "generation_error": ex.get("generation_error"),
                "repair_attempted": bool(ex.get("repair_attempted", False)),
                "repair_success": ex.get("repair_success"),
                "exact_match": self.matcher.compare(pred, gold, ex) if pred and gold else False,
            }
            pred_wall = time.perf_counter()
            try:
                pe = self.executor.execute(pred, db)
            except Exception as e:
                pe = None
                r["predicted_execution_exception"] = str(e)
            r["predicted_execution_wall_seconds"] = time.perf_counter() - pred_wall
            gold_wall = time.perf_counter()
            try:
                ge = self.executor.execute(gold, db)
            except Exception as e:
                ge = None
                r["gold_execution_exception"] = str(e)
            r["gold_execution_wall_seconds"] = time.perf_counter() - gold_wall

            r["predicted_execution_success"] = bool(self._get(pe, "success", False))
            r["gold_execution_success"] = bool(self._get(ge, "success", False))
            r["predicted_execution_seconds"] = self._get(pe, "execution_seconds")
            r["gold_execution_seconds"] = self._get(ge, "execution_seconds")
            r["predicted_execution_error"] = self._get(pe, "error")
            r["gold_execution_error"] = self._get(ge, "error")
            r["valid_sql"], r["validity_basis"] = self._validate(pred, db, pe)
            r["execution_match"] = (
                execution_results_match(self._get(pe, "rows", []), self._get(ge, "rows", []), pred, gold)
                if r["predicted_execution_success"] and r["gold_execution_success"] else False
            )
            records.append(r)

        n = len(records)
        valid = sum(x["valid_sql"] for x in records)
        em = sum(x["exact_match"] for x in records)
        ex = sum(x["execution_match"] for x in records)
        exec_ok = sum(x["predicted_execution_success"] for x in records)
        repairs = [x for x in records if x["repair_attempted"]]
        repair_ok = sum(bool(x["repair_success"]) for x in repairs)
        rate = lambda a, b: a / b if b else None
        summary = {
            "sample_count": n, "exact_match_count": em, "exact_match_rate": rate(em, n),
            "exact_match_protocol": self.matcher.protocol,
            "execution_match_count": ex, "execution_match_rate": rate(ex, n),
            "execution_match_protocol": "same_database_result_comparison",
            "valid_sql_count": valid, "valid_sql_rate": rate(valid, n),
            "validity_basis": "sql_validator" if self.validator is not None and self.database_path_resolver else "executor_success_proxy",
            "predicted_execution_success_count": exec_ok,
            "predicted_execution_success_rate": rate(exec_ok, n),
            "repair_attempt_count": len(repairs), "repair_success_count": repair_ok,
            "repair_success_rate": rate(repair_ok, len(repairs)),
            "mean_generation_seconds": self._mean([x["generation_seconds"] for x in records]),
            "mean_predicted_execution_seconds": self._mean([x["predicted_execution_seconds"] for x in records]),
            "mean_predicted_execution_wall_seconds": self._mean([x["predicted_execution_wall_seconds"] for x in records]),
            "evaluation_wall_seconds": time.perf_counter() - started,
        }
        metadata = {
            "experiment_name": self.config.experiment_name, "split": self.config.split,
            "model_name": self.config.model_name, "dataset_name": self.config.dataset_name,
            "max_samples": self.config.max_samples, "sample_seed": self.config.sample_seed,
            "execution_timeout_seconds": self.config.execution_timeout_seconds,
            "max_rows": self.config.max_rows,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "extra": self.config.metadata or {},
        }
        return {"metadata": metadata, "summary": summary, "records": records}
