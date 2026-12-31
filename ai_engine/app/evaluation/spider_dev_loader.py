from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


@dataclass(frozen=True)
class SpiderExample:
    """Single Spider development example with preserved provenance."""

    example_id: str
    source_index: int
    db_id: str
    question: str
    gold_sql: str

    def to_dict(self) -> dict:
        return asdict(self)


class SpiderDevLoader:
    """Deterministic loader for Spider dev.json without heavy ML dependencies."""

    def __init__(self, dev_json_path: str | Path) -> None:
        self.dev_json_path = Path(dev_json_path)

    def load(
        self,
        max_samples: Optional[int] = None,
        seed: Optional[int] = 42,
        db_ids: Optional[Sequence[str]] = None,
        split_prefix: str = "spider_dev",
    ) -> List[SpiderExample]:
        if not self.dev_json_path.is_file():
            raise FileNotFoundError(
                f"Spider dev.json not found at: {self.dev_json_path}"
            )

        with self.dev_json_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)

        if not isinstance(raw_data, list):
            raise ValueError(
                f"Expected a JSON list in {self.dev_json_path}, got {type(raw_data).__name__}"
            )

        allowed_dbs = {db.strip() for db in db_ids} if db_ids is not None else None
        examples: List[SpiderExample] = []

        for idx, item in enumerate(raw_data):
            if not isinstance(item, dict):
                raise ValueError(f"Record at index {idx} is not a JSON object.")

            db_id = str(item.get("db_id", "")).strip()
            question = str(item.get("question", "")).strip()
            gold_sql = str(item.get("query", "")).strip()

            if not db_id or not question or not gold_sql:
                raise ValueError(
                    f"Record at index {idx} is missing required fields (db_id, question, query)."
                )

            if allowed_dbs is not None and db_id not in allowed_dbs:
                continue

            examples.append(
                SpiderExample(
                    example_id=f"{split_prefix}_{idx:05d}",
                    source_index=idx,
                    db_id=db_id,
                    question=question,
                    gold_sql=gold_sql,
                )
            )

        if max_samples is not None:
            if max_samples < 0:
                raise ValueError("max_samples must be >= 0.")
            if max_samples == 0:
                return []
            if max_samples < len(examples):
                if seed is not None:
                    rng = random.Random(seed)
                    # Sample indices and sort to keep deterministic original ordering
                    chosen_indices = sorted(rng.sample(range(len(examples)), max_samples))
                    examples = [examples[i] for i in chosen_indices]
                else:
                    examples = examples[:max_samples]

        return examples