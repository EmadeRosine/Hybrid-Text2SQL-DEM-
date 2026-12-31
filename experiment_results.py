"""Reusable experiment result saving helpers for Text-to-SQL notebooks."""

import csv
import json
import os
import re
import time
import traceback
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional


def _safe_name(value: Any) -> str:
    """Convert a run label into a filesystem-safe folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "experiment")).strip("_")
    return cleaned or "experiment"


def create_results_dir(base_path: str, experiment_name: str = "experiment") -> str:
    """Create a timestamped results folder for one complete experiment run."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_path, "results", f"{_safe_name(experiment_name)}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> str:
    """Write a flexible CSV, preserving every key present in the row dictionaries."""
    keys: List[str] = []
    preferred = [
        "model", "split", "mode", "sample_index", "db_id", "question", "input", "gold_sql",
        "actual", "pred_sql", "prediction", "corrected_sql", "confidence", "exact_match",
        "execution_match", "valid_sql", "failure_label", "error", "pred_error", "raw_output",
    ]
    for key in preferred:
        if any(key in row for row in rows):
            keys.append(key)
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["message"])
        writer.writeheader()
        if rows:
            writer.writerows(rows)
        else:
            writer.writerow({"message": "No rows were generated."})
    return path


def save_predictions(rows: Iterable[Dict[str, Any]], output_dir: str) -> str:
    """Save row-level predictions and ground truth values to predictions.csv."""
    return _write_csv(os.path.join(output_dir, "predictions.csv"), list(rows or []))


def _as_number(value: Any) -> Optional[float]:
    """Convert numeric-like metrics to floats without failing on blanks."""
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_success(row: Dict[str, Any]) -> bool:
    """Decide whether a row is correct using the available metric columns."""
    for key in ("execution_match", "ex", "corrected_execution_match", "raw_execution_match"):
        value = _as_number(row.get(key))
        if value is not None:
            return value >= 1
    for key in ("exact_match", "em", "corrected_exact_match", "raw_exact_match"):
        value = _as_number(row.get(key))
        if value is not None:
            return value >= 1
    return False


def analyze_failed_cases(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze wrong, invalid, skipped, or low-quality predictions."""
    rows = list(rows or [])
    total = len(rows)
    failed = [row for row in rows if not _is_success(row)]
    missing_input = sum(
        1 for row in rows
        if not (row.get("question") or row.get("input")) or not (row.get("gold_sql") or row.get("actual"))
    )
    error_rows = [row for row in rows if row.get("error") or row.get("pred_error") or row.get("execution_error")]
    by_db = Counter(row.get("db_id", "unknown") for row in failed)
    by_family = Counter(row.get("query_family", "unknown") for row in failed)
    failure_labels = Counter(row.get("failure_label", "wrong_prediction") for row in failed)
    confidence_values = [_as_number(row.get("confidence")) for row in rows]
    confidence_values = [v for v in confidence_values if v is not None]
    return {
        "total_predictions": total,
        "correct_predictions": total - len(failed),
        "wrong_predictions": len(failed),
        "accuracy_pct": round(100 * (total - len(failed)) / max(1, total), 2),
        "missing_or_bad_input_rows": missing_input,
        "runtime_error_rows": len(error_rows),
        "failure_counts": dict(failure_labels),
        "errors_by_database_or_category": dict(by_db.most_common(20)),
        "errors_by_query_family": dict(by_family.most_common(20)),
        "confidence_summary": {
            "available": bool(confidence_values),
            "min": min(confidence_values) if confidence_values else None,
            "max": max(confidence_values) if confidence_values else None,
            "avg": round(sum(confidence_values) / len(confidence_values), 4) if confidence_values else None,
        },
    }


def save_metrics(rows: Iterable[Dict[str, Any]], output_dir: str, extra_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Save aggregate evaluation metrics to metrics.json."""
    rows = list(rows or [])
    total = len(rows)
    metrics = analyze_failed_cases(rows)
    for source, target in [
        ("em", "exact_match_pct"),
        ("exact_match", "exact_match_pct"),
        ("raw_exact_match", "raw_exact_match_pct"),
        ("corrected_exact_match", "corrected_exact_match_pct"),
        ("ex", "execution_match_pct"),
        ("execution_match", "execution_match_pct"),
        ("raw_execution_match", "raw_execution_match_pct"),
        ("corrected_execution_match", "corrected_execution_match_pct"),
        ("valid_sql", "valid_sql_pct"),
    ]:
        values = [_as_number(row.get(source)) for row in rows]
        values = [v for v in values if v is not None]
        if values:
            metrics[target] = round(100 * sum(values) / max(1, len(values)), 2)
    metrics["total"] = total
    if extra_metrics:
        metrics.update(extra_metrics)
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def save_failed_cases(rows: Iterable[Dict[str, Any]], output_dir: str) -> str:
    """Save incorrect, invalid, and errored predictions to failed_cases.csv."""
    failed = [row for row in list(rows or []) if not _is_success(row)]
    if not failed:
        failed = [{"message": "No failed cases found."}]
    return _write_csv(os.path.join(output_dir, "failed_cases.csv"), failed)


def log_errors(errors: Iterable[Any], output_dir: str) -> str:
    """Write runtime errors, skipped samples, and tracebacks to error_log.txt."""
    path = os.path.join(output_dir, "error_log.txt")
    errors = list(errors or [])
    with open(path, "w", encoding="utf-8") as f:
        if not errors:
            f.write("No runtime errors were captured.\n")
        for i, error in enumerate(errors, 1):
            f.write(f"[{i}] {error}\n")
    return path


def build_recommendations(metrics: Dict[str, Any]) -> List[str]:
    """Generate practical next steps from the observed failure patterns."""
    recs: List[str] = []
    if metrics.get("missing_or_bad_input_rows", 0):
        recs.append("Clean the dataset and validate required fields before inference.")
    if metrics.get("runtime_error_rows", 0):
        recs.append("Add better exception handling around SQL generation, SQL execution, and skipped samples.")
    failures = metrics.get("failure_counts", {}) or {}
    if failures.get("invalid_sql_unknown_table") or failures.get("invalid_sql_unknown_column"):
        recs.append("Improve schema linking and restrict generation to valid tables and columns.")
    if failures.get("missing_join") or failures.get("missing_nested_query"):
        recs.append("Add more few-shot examples for joins and nested queries, especially from the same database.")
    if failures.get("wrong_or_missing_aggregation") or failures.get("missing_group_by"):
        recs.append("Strengthen preprocessing and prompts for aggregation, grouping, ordering, and limit patterns.")
    if metrics.get("accuracy_pct", 100) < 50:
        recs.append("Tune hyperparameters or improve the model architecture because overall accuracy is low.")
        recs.append("Collect more training/evaluation data and check for class imbalance across query families.")
    confidence = metrics.get("confidence_summary", {}) or {}
    if confidence.get("available") and confidence.get("avg") is not None and confidence.get("avg") < 0.5:
        recs.append("Review low-confidence predictions and consider calibration or confidence-based fallback logic.")
    recs.extend([
        "Improve preprocessing and clean noisy or missing dataset values.",
        "Balance classes or query families when one category has many errors.",
        "Use better evaluation metrics where exact match is too strict, such as execution accuracy and query-family breakdowns.",
        "Improve model architecture or prompting if underfitting/overfitting patterns persist.",
        "Save model checkpoints for reproducible comparisons.",
        "Check labels manually for high-impact failures to rule out wrong ground truth SQL.",
        "Verify feature scaling and input formatting if the model is reused outside the Spider Text-to-SQL format.",
    ])
    seen = set()
    return [r for r in recs if not (r in seen or seen.add(r))]


def write_experiment_summary(rows: Iterable[Dict[str, Any]], metrics: Dict[str, Any], output_dir: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Write a plain-English analysis summary to experiment_summary.txt."""
    metadata = metadata or {}
    path = os.path.join(output_dir, "experiment_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Experiment Summary\n")
        f.write("==================\n\n")
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")
        if metadata:
            f.write("\n")
        f.write(f"Total predictions: {metrics.get('total_predictions', metrics.get('total', 0))}\n")
        f.write(f"Correct predictions: {metrics.get('correct_predictions', 0)}\n")
        f.write(f"Wrong predictions: {metrics.get('wrong_predictions', 0)}\n")
        f.write(f"Accuracy: {metrics.get('accuracy_pct', 0)}%\n")
        f.write(f"Runtime/skipped/error rows: {metrics.get('runtime_error_rows', 0)}\n")
        f.write(f"Missing or bad input rows: {metrics.get('missing_or_bad_input_rows', 0)}\n\n")
        f.write("Failure patterns:\n")
        for label, count in (metrics.get("failure_counts", {}) or {}).items():
            f.write(f"- {label}: {count}\n")
        f.write("\nLikely reasons for poor predictions:\n")
        f.write("- Noisy input data, missing values, wrong labels, or incompatible input format.\n")
        f.write("- Class imbalance or insufficient training data for harder SQL categories.\n")
        f.write("- Poor preprocessing, weak schema linking, model underfitting/overfitting, or wrong feature scaling.\n")
    return path


def write_recommendations(metrics: Dict[str, Any], output_dir: str) -> str:
    """Write recommended next actions to recommendations.txt."""
    path = os.path.join(output_dir, "recommendations.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Recommendations\n")
        f.write("===============\n\n")
        for rec in build_recommendations(metrics):
            f.write(f"- {rec}\n")
    return path


def save_experiment_results(rows: Iterable[Dict[str, Any]], base_path: str, experiment_name: str = "experiment", metadata: Optional[Dict[str, Any]] = None, errors: Optional[Iterable[Any]] = None, extra_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Create the complete result bundle required after an experiment run."""
    rows = list(rows or [])
    output_dir = create_results_dir(base_path, experiment_name)
    paths = {
        "output_dir": output_dir,
        "predictions": save_predictions(rows, output_dir),
        "failed_cases": save_failed_cases(rows, output_dir),
        "error_log": log_errors(errors, output_dir),
    }
    metrics = save_metrics(rows, output_dir, extra_metrics=extra_metrics)
    paths["metrics"] = os.path.join(output_dir, "metrics.json")
    paths["experiment_summary"] = write_experiment_summary(rows, metrics, output_dir, metadata=metadata)
    paths["recommendations"] = write_recommendations(metrics, output_dir)
    print(f"Complete experiment results saved to: {output_dir}")
    return {"output_dir": output_dir, "metrics": metrics, "paths": paths}


def format_exception(exc: BaseException, sample_index: Optional[int] = None) -> str:
    """Format an exception with optional sample context for error_log.txt."""
    prefix = f"sample_index={sample_index}: " if sample_index is not None else ""
    return prefix + "".join(traceback.format_exception_only(type(exc), exc)).strip()
