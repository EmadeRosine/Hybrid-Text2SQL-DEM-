from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ai_engine.app.evaluation.spider_dev_loader import SpiderExample


@dataclass
class PredictionRecord:
    """Structured prediction record preserving pre-repair and post-repair SQL."""

    example_id: str
    source_index: int
    db_id: str
    question: str
    gold_sql: str
    pre_repair_sql: str = ""
    repaired_sql: Optional[str] = None
    predicted_sql: str = ""
    repair_attempted: bool = False
    repair_success: Optional[bool] = None
    generation_seconds: float = 0.0
    generation_error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PredictionRecord":
        return cls(
            example_id=data["example_id"],
            source_index=int(data.get("source_index", -1)),
            db_id=data["db_id"],
            question=data["question"],
            gold_sql=data["gold_sql"],
            pre_repair_sql=data.get("pre_repair_sql", ""),
            repaired_sql=data.get("repaired_sql"),
            predicted_sql=data.get("predicted_sql", ""),
            repair_attempted=bool(data.get("repair_attempted", False)),
            repair_success=data.get("repair_success"),
            generation_seconds=float(data.get("generation_seconds", 0.0)),
            generation_error=data.get("generation_error"),
            metadata=dict(data.get("metadata") or {}),
        )


def _normalize_pipeline_output(output: Any) -> Dict[str, Any]:
    """
    Accepts either:
      - a plain SQL string (treated as pre_repair_sql and final predicted_sql)
      - a dict containing keys like pre_repair_sql / generated_sql / predicted_sql /
        repaired_sql / repair_attempted / repair_success / metadata
    """
    if isinstance(output, str):
        sql = output.strip()
        return {
            "pre_repair_sql": sql,
            "repaired_sql": None,
            "predicted_sql": sql,
            "repair_attempted": False,
            "repair_success": None,
            "metadata": {},
        }

    if isinstance(output, dict):
        pre_repair = str(
            output.get("pre_repair_sql")
            or output.get("generated_sql")
            or output.get("sql")
            or output.get("predicted_sql")
            or ""
        ).strip()
        repaired_raw = output.get("repaired_sql")
        repaired = str(repaired_raw).strip() if repaired_raw is not None else None
        repair_attempted = bool(output.get("repair_attempted", False))
        repair_success = output.get("repair_success")

        if "predicted_sql" in output and output["predicted_sql"] is not None:
            final_sql = str(output["predicted_sql"]).strip()
        elif repaired:
            final_sql = repaired
        else:
            final_sql = pre_repair

        return {
            "pre_repair_sql": pre_repair,
            "repaired_sql": repaired,
            "predicted_sql": final_sql,
            "repair_attempted": repair_attempted,
            "repair_success": repair_success,
            "metadata": dict(output.get("metadata") or {}),
        }

    raise TypeError(
        f"pipeline_fn must return str or dict, got {type(output).__name__}"
    )


class SpiderPredictionRunner:
    """
    Runs an existing end-to-end Text-to-SQL pipeline callback over Spider examples,
    records generation latency and failures safely, and persists JSONL predictions.
    """

    def __init__(self, pipeline_fn: Callable[[SpiderExample], Any]) -> None:
        self.pipeline_fn = pipeline_fn

    def run(
        self,
        examples: Iterable[SpiderExample],
        output_jsonl_path: Optional[str | Path] = None,
    ) -> List[PredictionRecord]:
        records: List[PredictionRecord] = []
        out_path = Path(output_jsonl_path) if output_jsonl_path else None

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            # Clear file before incremental streaming write
            out_path.write_text("", encoding="utf-8")

        for example in examples:
            start = time.perf_counter()
            try:
                raw_output = self.pipeline_fn(example)
                elapsed = time.perf_counter() - start
                parsed = _normalize_pipeline_output(raw_output)
                record = PredictionRecord(
                    example_id=example.example_id,
                    source_index=example.source_index,
                    db_id=example.db_id,
                    question=example.question,
                    gold_sql=example.gold_sql,
                    pre_repair_sql=parsed["pre_repair_sql"],
                    repaired_sql=parsed["repaired_sql"],
                    predicted_sql=parsed["predicted_sql"],
                    repair_attempted=parsed["repair_attempted"],
                    repair_success=parsed["repair_success"],
                    generation_seconds=elapsed,
                    generation_error=None,
                    metadata=parsed["metadata"],
                )
            except Exception as exc:
                elapsed = time.perf_counter() - start
                record = PredictionRecord(
                    example_id=example.example_id,
                    source_index=example.source_index,
                    db_id=example.db_id,
                    question=example.question,
                    gold_sql=example.gold_sql,
                    pre_repair_sql="",
                    repaired_sql=None,
                    predicted_sql="",
                    repair_attempted=False,
                    repair_success=None,
                    generation_seconds=elapsed,
                    generation_error=f"{type(exc).__name__}: {exc}",
                    metadata={},
                )

            records.append(record)
            if out_path is not None:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        return records

    @staticmethod
    def save_jsonl(
        records: Iterable[PredictionRecord],
        output_jsonl_path: str | Path,
    ) -> Path:
        out_path = Path(output_jsonl_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return out_path

    @staticmethod
    def load_jsonl(input_jsonl_path: str | Path) -> List[PredictionRecord]:
        in_path = Path(input_jsonl_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Predictions JSONL not found: {in_path}")

        records: List[PredictionRecord] = []
        with in_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_no} of {in_path}: {exc}"
                    ) from exc
                records.append(PredictionRecord.from_dict(payload))
        return records