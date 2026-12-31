"""
The framework deliberately uses only Spider training examples for retrieval.
Gold SQL is used only after prediction for evaluation and error analysis.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import os
import platform
import re
import sqlite3
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class ExperimentMode:
    name: str
    retrieval: str
    schema_linking: str
    self_heal: bool


@dataclass(frozen=True)
class PromptConfig:
    translation_rules: Tuple[str, ...]
    repair_rules: Tuple[str, ...]
    analysis_headings: Tuple[str, ...]


@dataclass(frozen=True)
class ValidationConfig:
    strict_schema: bool = True
    repair_join_risk: bool = True
    max_repairs: int = 2


DEFAULT_PROMPT_CONFIG = PromptConfig(
    translation_rules=(
        "Use only tables and columns shown in the schema.",
        "Do not add JOIN, GROUP BY, ORDER BY, DISTINCT, or LIMIT unless required by the question.",
        "Prefer the smallest SQL query that answers the question.",
        "When a question can be answered from one table, do not join extra tables.",
        '"oldest" or descending age requires ORDER BY age DESC.',
        '"youngest" or ascending age requires ORDER BY age ASC.',
        '"different", "distinct", or "unique" normally requires SELECT DISTINCT.',
        "Use foreign-key relations for joins.",
    ),
    repair_rules=(
        "Use only tables and columns shown in the schema.",
        "Remove invented tables, invented columns, and unnecessary joins.",
        "Preserve the question intent while returning one read-only SQLite query.",
    ),
    analysis_headings=(
        "Dominant error patterns",
        "Likely causes in retrieval, schema linking, prompting, or generation",
        "Setting-specific recommendations",
        "What should be compared with the other settings",
    ),
)


EXPERIMENT_MODES = [
    ExperimentMode("zero_shot_current_schema", "none", "lexical", False),
    ExperimentMode("zero_shot_embedding_schema", "none", "embedding", False),
    ExperimentMode("few_shot_current", "lexical", "lexical", False),
    ExperimentMode("few_shot_embedding", "embedding", "embedding", False),
    ExperimentMode("zero_shot_embedding_self_heal", "none", "embedding", True),
    ExperimentMode("few_shot_embedding_self_heal", "embedding", "embedding", True),
]


SQL_KEYWORDS = {
    "all", "and", "as", "asc", "avg", "between", "by", "case", "count",
    "desc", "distinct", "else", "end", "except", "exists", "from", "full",
    "group", "having", "in", "inner", "intersect", "is", "join", "left",
    "like", "limit", "max", "min", "not", "null", "offset", "on", "or",
    "order", "outer", "right", "select", "sum", "then", "union", "when",
    "where", "with",
}

STOPWORDS = {
    "a", "an", "and", "are", "all", "by", "do", "does", "for", "from",
    "give", "how", "in", "is", "list", "of", "on", "show", "that", "the",
    "to", "what", "where", "which", "who", "with",
}


def safe_name(value: Any) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    return value.strip("_") or "experiment"


def tokenize(text: Any) -> List[str]:
    return [
        token
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?", str(text).lower())
        if token not in STOPWORDS
    ]


def clean_sql(sql: Any) -> str:
    text = str(sql or "").replace("```sql", "").replace("```", "").strip()
    if "SQL:" in text:
        text = text.split("SQL:")[-1].strip()
    match = re.search(r"(?is)\b(select|with)\b.+", text)
    if match:
        text = match.group(0)
    text = text.split(";")[0].strip()
    return re.sub(r"\s+", " ", text)


def format_rules(rules: Sequence[str]) -> str:
    return "\n".join(f"- {rule}" for rule in rules)


def normalize_sql(sql: Any) -> str:
    text = clean_sql(sql).lower()
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s*=\s*", " = ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().rstrip(";")


def question_family(question: str) -> str:
    """Predict a query family from the question without using gold SQL."""
    q = f" {question.lower()} "
    labels = []
    if any(term in q for term in [" average ", " minimum ", " maximum ", " total ", " count ", " how many "]):
        labels.append("aggregation")
    if any(term in q for term in [" each ", " per ", " grouped ", " for every "]):
        labels.append("grouping")
    if any(term in q for term in [" oldest ", " youngest ", " highest ", " lowest ", " top ", " first ", " last "]):
        labels.append("ordering")
    if any(term in q for term in [" different ", " distinct ", " unique "]):
        labels.append("distinct")
    if any(term in q for term in [" between ", " above ", " below ", " more than ", " less than ", " where "]):
        labels.append("filter")
    if any(term in q for term in [" both ", " together ", " corresponding ", " related "]):
        labels.append("possible_join")
    return "+".join(labels) if labels else "simple_select"


def sql_family(sql: str) -> str:
    text = f" {normalize_sql(sql)} "
    labels = []
    if " join " in text:
        labels.append("join")
    if text.count(" select ") > 1:
        labels.append("nested")
    if " group by " in text or " having " in text:
        labels.append("grouping")
    if any(fn in text for fn in ["count(", "avg(", "min(", "max(", "sum("]):
        labels.append("aggregation")
    if " order by " in text:
        labels.append("ordering")
    if " distinct " in text:
        labels.append("distinct")
    if " where " in text:
        labels.append("filter")
    if any(term in text for term in [" union ", " intersect ", " except "]):
        labels.append("set_operation")
    return "+".join(labels) if labels else "simple_select"


def sql_operator_set(sql: str) -> List[str]:
    text = f" {normalize_sql(sql)} "
    operators = []
    checks = [
        ("join", " join " in text),
        ("nested", text.count(" select ") > 1),
        ("group_by", " group by " in text),
        ("having", " having " in text),
        ("order_by", " order by " in text),
        ("distinct", " distinct " in text),
        ("where", " where " in text),
        ("limit", " limit " in text),
        ("aggregation", any(fn in text for fn in ["count(", "avg(", "min(", "max(", "sum("])),
        ("set_operation", any(term in text for term in [" union ", " intersect ", " except "])),
    ]
    for name, present in checks:
        if present:
            operators.append(name)
    return operators or ["simple_select"]


def question_operator_set(question: str) -> List[str]:
    family = set(question_family(question).split("+"))
    operators = []
    if "aggregation" in family:
        operators.append("aggregation")
    if "grouping" in family:
        operators.append("group_by")
    if "ordering" in family:
        operators.append("order_by")
    if "distinct" in family:
        operators.append("distinct")
    if "filter" in family:
        operators.append("where")
    if "possible_join" in family:
        operators.append("join")
    return operators or ["simple_select"]


def overlap_score(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = {str(item).lower() for item in left if str(item)}
    right_set = {str(item).lower() for item in right if str(item)}
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def strip_sql_literals(sql: str) -> str:
    return re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", " ", clean_sql(sql))


def schema_lookup(schema: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, Dict[str, str]]]:
    table_lookup = {table.lower(): table for table in schema["tables"]}
    column_lookup = {
        table.lower(): {
            column["name"].lower(): column["name"]
            for column in information["columns"]
        }
        for table, information in schema["tables"].items()
    }
    return table_lookup, column_lookup


def table_aliases(sql: str, schema: Dict[str, Any]) -> Tuple[Dict[str, str], List[str], List[str]]:
    query = strip_sql_literals(sql)
    table_lookup, _ = schema_lookup(schema)
    aliases: Dict[str, str] = {}
    referenced_tables: List[str] = []
    unknown_tables: List[str] = []
    reserved_aliases = {
        "on", "where", "join", "left", "right", "inner", "outer", "full",
        "cross", "group", "order", "limit", "having", "union",
    }
    pattern = re.compile(
        r"(?i)\b(?:from|join)\s+([A-Za-z_][A-Za-z0-9_]*)"
        r"(?:\s+(?:as\s+)?([A-Za-z_][A-Za-z0-9_]*))?"
    )
    for table, alias in pattern.findall(query):
        resolved_table = table_lookup.get(table.lower())
        if not resolved_table:
            unknown_tables.append(table)
            continue
        referenced_tables.append(resolved_table)
        aliases[table.lower()] = resolved_table
        if alias and alias.lower() not in reserved_aliases:
            aliases[alias.lower()] = resolved_table
    return aliases, referenced_tables, sorted(set(unknown_tables))


def schema_reference_issues(sql: str, schema: Dict[str, Any]) -> List[str]:
    query = strip_sql_literals(sql)
    aliases, referenced_tables, unknown_tables = table_aliases(query, schema)
    _, column_lookup = schema_lookup(schema)
    issues = [f"unknown_table:{table}" for table in unknown_tables]

    qualified_matches = re.findall(
        r"(?i)\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b",
        query,
    )
    for qualifier, column in qualified_matches:
        resolved_table = aliases.get(qualifier.lower())
        if not resolved_table:
            issues.append(f"unknown_table_or_alias:{qualifier}")
            continue
        if column.lower() not in column_lookup.get(resolved_table.lower(), {}):
            issues.append(f"unknown_column:{qualifier}.{column}")

    qualified_columns = {column.lower() for _, column in qualified_matches}
    search_tables = referenced_tables or list(schema["tables"])
    known_unqualified = {
        column
        for table in search_tables
        for column in column_lookup.get(table.lower(), {})
    }
    function_names = {"avg", "count", "date", "max", "min", "strftime", "sum"}
    for identifier in re.findall(r"(?i)\b[A-Za-z_][A-Za-z0-9_]*\b", query):
        lowered = identifier.lower()
        if lowered in SQL_KEYWORDS or lowered in function_names:
            continue
        if lowered in aliases or lowered in {table.lower() for table in referenced_tables}:
            continue
        if lowered in qualified_columns or lowered in known_unqualified:
            continue
        if re.search(rf"(?i)\bas\s+{re.escape(identifier)}\b", query):
            continue
        if re.search(rf"(?i)\b{re.escape(identifier)}\s*[\.(]", query):
            continue
        issues.append(f"unknown_identifier:{identifier}")
    return sorted(set(issues))


def extract_schema_references(sql: str, schema: Dict[str, Any]) -> Dict[str, List[str]]:
    query = strip_sql_literals(sql)
    aliases, referenced_tables, _ = table_aliases(query, schema)
    _, column_lookup = schema_lookup(schema)
    table_set = set(referenced_tables)
    column_set = set()

    for qualifier, column in re.findall(
        r"(?i)\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b",
        query,
    ):
        table = aliases.get(qualifier.lower())
        if table and column.lower() in column_lookup.get(table.lower(), {}):
            table_set.add(table)
            column_set.add(f"{table}.{column_lookup[table.lower()][column.lower()]}")

    search_tables = list(table_set) or list(schema["tables"])
    for identifier in re.findall(r"(?i)\b[A-Za-z_][A-Za-z0-9_]*\b", query):
        lowered = identifier.lower()
        if lowered in SQL_KEYWORDS or lowered in aliases:
            continue
        for table in search_tables:
            resolved = column_lookup.get(table.lower(), {}).get(lowered)
            if resolved:
                table_set.add(table)
                column_set.add(f"{table}.{resolved}")

    return {
        "tables": sorted(table_set),
        "columns": sorted(column_set),
    }


def schema_linking_recall(
    selected_tables: Sequence[str],
    selected_columns: Dict[str, Sequence[str]],
    gold_sql: str,
    schema: Dict[str, Any],
) -> Dict[str, Any]:
    gold_refs = extract_schema_references(gold_sql, schema)
    selected_table_set = {table.lower() for table in selected_tables}
    selected_column_set = {
        f"{table}.{column}".lower()
        for table, columns in selected_columns.items()
        for column in columns
    }
    gold_table_set = {table.lower() for table in gold_refs["tables"]}
    gold_column_set = {column.lower() for column in gold_refs["columns"]}

    table_hits = len(selected_table_set & gold_table_set)
    column_hits = len(selected_column_set & gold_column_set)
    return {
        "gold_tables": gold_refs["tables"],
        "gold_columns": gold_refs["columns"],
        "table_recall": round(table_hits / max(1, len(gold_table_set)), 4),
        "table_precision": round(table_hits / max(1, len(selected_table_set)), 4),
        "column_recall": round(column_hits / max(1, len(gold_column_set)), 4),
        "column_precision": round(column_hits / max(1, len(selected_column_set)), 4),
    }


def closest_name(name: str, candidates: Sequence[str], cutoff: float = 0.82) -> Optional[str]:
    candidate_list = list(candidates)
    lowered = name.lower()
    for candidate in candidate_list:
        option = candidate.lower()
        if lowered == option or lowered.endswith(f"_{option}") or option.endswith(f"_{lowered}"):
            return candidate
    for candidate in candidate_list:
        option = candidate.lower()
        if len(option) >= 4 and option in lowered:
            return candidate
    matches = difflib.get_close_matches(name, candidate_list, n=1, cutoff=cutoff)
    return matches[0] if matches else None


def repair_invalid_identifiers(sql: str, schema: Dict[str, Any]) -> Tuple[str, List[Dict[str, str]]]:
    query = clean_sql(sql)
    if not query:
        return query, []

    changes: List[Dict[str, str]] = []
    aliases, referenced_tables, unknown_tables = table_aliases(query, schema)
    table_lookup, column_lookup = schema_lookup(schema)
    repaired = query

    for table in unknown_tables:
        replacement = closest_name(table.lower(), list(table_lookup))
        if replacement:
            actual = table_lookup[replacement]
            repaired = re.sub(rf"(?i)\b{re.escape(table)}\b", actual, repaired)
            changes.append({"kind": "table", "from": table, "to": actual})

    aliases, referenced_tables, _ = table_aliases(repaired, schema)
    search_tables = referenced_tables or list(schema["tables"])

    for qualifier, column in re.findall(
        r"(?i)\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b",
        repaired,
    ):
        table = aliases.get(qualifier.lower())
        if not table:
            continue
        columns = column_lookup.get(table.lower(), {})
        if column.lower() in columns:
            continue
        replacement = closest_name(column.lower(), list(columns), cutoff=0.65)
        if replacement:
            actual = columns[replacement]
            repaired = re.sub(
                rf"(?i)\b{re.escape(qualifier)}\.{re.escape(column)}\b",
                f"{qualifier}.{actual}",
                repaired,
            )
            changes.append({
                "kind": "qualified_column",
                "from": f"{qualifier}.{column}",
                "to": f"{qualifier}.{actual}",
            })

    known_unqualified = {
        column
        for table in search_tables
        for column in column_lookup.get(table.lower(), {})
    }
    function_names = {"avg", "count", "date", "max", "min", "strftime", "sum"}
    for identifier in sorted(
        set(re.findall(r"(?i)\b[A-Za-z_][A-Za-z0-9_]*\b", repaired)),
        key=len,
        reverse=True,
    ):
        lowered = identifier.lower()
        if lowered in SQL_KEYWORDS or lowered in function_names:
            continue
        if lowered in aliases or lowered in {table.lower() for table in referenced_tables}:
            continue
        if lowered in known_unqualified:
            continue
        if re.search(rf"(?i)\b(as|from|join)\s+{re.escape(identifier)}\b", repaired):
            continue
        candidate_columns = sorted(known_unqualified)
        replacement = closest_name(lowered, candidate_columns, cutoff=0.65)
        if replacement:
            repaired = re.sub(rf"(?i)\b{re.escape(identifier)}\b", replacement, repaired)
            changes.append({"kind": "unqualified_column", "from": identifier, "to": replacement})

    repaired = clean_sql(repaired)
    valid, _ = validate_schema_references(repaired, schema)
    if changes and valid:
        return repaired, changes
    return query, []


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * fraction) - 1))
    return float(ordered[index])


def process_memory_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


class CorrectionBank:
    """Persistent, review-controlled bank of corrected failed predictions.

    Only entries with status="approved" are allowed into few-shot retrieval.
    Experiment failures are added as status="pending_review", preventing gold
    evaluation answers from leaking into later settings automatically.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries = self._load()
        self.known_ids = {entry.get("entry_id") for entry in self.entries}

    def _load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        entries = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return entries

    @staticmethod
    def _entry_id(db_id: str, question: str, predicted_sql: str) -> str:
        content = "\n".join([
            str(db_id).strip().lower(),
            str(question).strip().lower(),
            normalize_sql(predicted_sql),
        ])
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:20]

    def approved_examples(self) -> List[Dict[str, Any]]:
        examples = []
        for entry in self.entries:
            if (
                entry.get("status") != "approved"
                or not entry.get("retrieval_eligible", False)
            ):
                continue
            corrected_sql = entry.get("corrected_sql", "")
            if not corrected_sql:
                continue
            examples.append({
                "question": entry.get("question", ""),
                "query": corrected_sql,
                "db_id": entry.get("db_id", ""),
                "source": "approved_correction_bank",
            })
        return examples

    def add_pending(
        self,
        *,
        model_id: str,
        mode: str,
        db_id: str,
        question: str,
        predicted_sql: str,
        corrected_sql: str,
        failure_label: str,
        predicted_error: str,
    ) -> bool:
        entry_id = self._entry_id(db_id, question, predicted_sql)
        if entry_id in self.known_ids:
            return False
        entry = {
            "entry_id": entry_id,
            "status": "pending_review",
            "retrieval_eligible": False,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model_id,
            "mode": mode,
            "db_id": db_id,
            "question": question,
            "failed_sql": predicted_sql,
            "corrected_sql": corrected_sql,
            "failure_label": failure_label,
            "predicted_error": predicted_error,
            "review_notes": "",
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.entries.append(entry)
        self.known_ids.add(entry_id)
        return True

    def stats(self) -> Dict[str, int]:
        statuses = Counter(entry.get("status", "unknown") for entry in self.entries)
        return {
            "total": len(self.entries),
            "approved": statuses.get("approved", 0),
            "retrieval_eligible": sum(
                bool(entry.get("retrieval_eligible", False))
                for entry in self.entries
            ),
            "pending_review": statuses.get("pending_review", 0),
            "rejected": statuses.get("rejected", 0),
        }


def approve_correction_bank_entries(
    bank_path: str,
    entry_ids: Sequence[str],
    review_notes: str = "",
    retrieval_eligible: bool = False,
) -> int:
    """Approve reviewed entries and atomically rewrite the JSONL bank."""
    path = Path(bank_path)
    bank = CorrectionBank(path)
    requested = set(entry_ids)
    approved_count = 0
    for entry in bank.entries:
        if entry.get("entry_id") in requested:
            entry["status"] = "approved"
            entry["reviewed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            entry["review_notes"] = review_notes
            entry["retrieval_eligible"] = bool(retrieval_eligible)
            approved_count += 1
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for entry in bank.entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return approved_count


def apply_correction_bank_review(
    bank_path: str,
    review_csv_path: str,
) -> Dict[str, int]:
    """Apply a reviewed correction_bank_review.csv to the JSONL bank.

    Review CSV rows may set status to approved or rejected. Truthy values in
    retrieval_eligible allow approved corrections into future few-shot pools.
    """
    path = Path(bank_path)
    review_path = Path(review_csv_path)
    bank = CorrectionBank(path)
    by_id = {entry.get("entry_id"): entry for entry in bank.entries}
    counts = Counter()
    if not review_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_path}")

    with review_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            entry = by_id.get(row.get("entry_id"))
            if not entry:
                counts["missing"] += 1
                continue
            status = (row.get("status") or entry.get("status") or "").strip().lower()
            if status not in {"approved", "rejected", "pending_review"}:
                counts["invalid_status"] += 1
                continue
            entry["status"] = status
            entry["reviewed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            if row.get("corrected_sql"):
                entry["corrected_sql"] = row["corrected_sql"]
            if row.get("review_notes"):
                entry["review_notes"] = row["review_notes"]
            eligible = str(row.get("retrieval_eligible", "")).strip().lower()
            entry["retrieval_eligible"] = (
                status == "approved"
                and eligible in {"1", "true", "yes", "y", "approved"}
            )
            counts[status] += 1

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for entry in bank.entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    temporary.replace(path)
    counts["total_bank_entries"] = len(bank.entries)
    counts["retrieval_eligible"] = sum(
        int(entry.get("status") == "approved" and entry.get("retrieval_eligible"))
        for entry in bank.entries
    )
    return dict(counts)


class LocalCausalLLM:
    def __init__(self, model_id: str, device: Optional[str] = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading generation model {model_id} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                rendered = prompt
        else:
            rendered = prompt

        inputs = self.tokenizer(
            rendered,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.device)
        input_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][input_length:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


class EmbeddingEncoder:
    """Small pretrained encoder; no task-specific training is required."""

    def __init__(self, model_id: str = DEFAULT_EMBEDDING_MODEL, device: str = "cpu"):
        self.model_id = model_id
        self.device = device
        print(f"Loading embedding model {model_id} on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.to(device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> torch.Tensor:
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                output = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            batches.append(pooled.cpu())
        return torch.cat(batches, dim=0) if batches else torch.empty((0, 0))


class SchemaCatalog:
    def __init__(self, database_root: Path):
        self.database_root = database_root
        self.cache: Dict[str, Dict[str, Any]] = {}

    def db_path(self, db_id: str) -> Path:
        return self.database_root / db_id / f"{db_id}.sqlite"

    def load(self, db_id: str) -> Dict[str, Any]:
        if db_id in self.cache:
            return self.cache[db_id]

        db_path = self.db_path(db_id)
        connection = sqlite3.connect(str(db_path))
        cursor = connection.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        table_names = [row[0] for row in cursor.fetchall()]
        schema = {"tables": {}, "foreign_keys": []}

        for table in table_names:
            safe_table = table.replace('"', '""')
            cursor.execute(f'PRAGMA table_info("{safe_table}")')
            columns = []
            for _, name, dtype, _, _, primary_key in cursor.fetchall():
                columns.append({
                    "name": name,
                    "type": dtype or "TEXT",
                    "primary_key": bool(primary_key),
                })

            cursor.execute(f'PRAGMA foreign_key_list("{safe_table}")')
            foreign_keys = []
            for row in cursor.fetchall():
                item = {
                    "from_table": table,
                    "from_column": row[3],
                    "to_table": row[2],
                    "to_column": row[4],
                }
                foreign_keys.append(item)
                schema["foreign_keys"].append(item)
            schema["tables"][table] = {
                "columns": columns,
                "foreign_keys": foreign_keys,
            }

        connection.close()
        self.cache[db_id] = schema
        return schema

    @staticmethod
    def all_schema_text(schema: Dict[str, Any]) -> str:
        lines = []
        for table, information in schema["tables"].items():
            columns = []
            for column in information["columns"]:
                marker = " primary key" if column["primary_key"] else ""
                columns.append(f'{column["name"]} {column["type"]}{marker}')
            lines.append(f"Table {table}: " + ", ".join(columns))
        if schema["foreign_keys"]:
            relations = [
                f'{fk["from_table"]}.{fk["from_column"]} -> '
                f'{fk["to_table"]}.{fk["to_column"]}'
                for fk in schema["foreign_keys"]
            ]
            lines.append("Foreign keys: " + "; ".join(relations))
        return "\n".join(lines)

    @staticmethod
    def descriptors(schema: Dict[str, Any]) -> Tuple[List[str], List[Tuple[str, str]]]:
        texts = []
        keys = []
        for table, information in schema["tables"].items():
            column_names = " ".join(column["name"] for column in information["columns"])
            texts.append(f"table {table} columns {column_names}")
            keys.append(("table", table))
            for column in information["columns"]:
                texts.append(
                    f'table {table} column {column["name"]} '
                    f'type {column["type"]}'
                )
                keys.append((table, column["name"]))
        return texts, keys

    @staticmethod
    def serialize_selection(
        schema: Dict[str, Any],
        selected_tables: Sequence[str],
        selected_columns: Dict[str, Sequence[str]],
    ) -> str:
        lines = []
        selected_table_set = set(selected_tables)
        for table in selected_tables:
            if table not in schema["tables"]:
                continue
            allowed_columns = set(selected_columns.get(table, []))
            columns = []
            for column in schema["tables"][table]["columns"]:
                if allowed_columns and column["name"] not in allowed_columns:
                    continue
                marker = " primary key" if column["primary_key"] else ""
                columns.append(f'{column["name"]} {column["type"]}{marker}')
            lines.append(f"Table {table}: " + ", ".join(columns))

        relations = []
        for foreign_key in schema["foreign_keys"]:
            if (
                foreign_key["from_table"] in selected_table_set
                and foreign_key["to_table"] in selected_table_set
            ):
                relations.append(
                    f'{foreign_key["from_table"]}.{foreign_key["from_column"]} -> '
                    f'{foreign_key["to_table"]}.{foreign_key["to_column"]}'
                )
        if relations:
            lines.append("Foreign keys: " + "; ".join(relations))
        return "\n".join(lines)


class SchemaLinker:
    def __init__(self, embedder: EmbeddingEncoder):
        self.embedder = embedder
        self.embedding_cache: Dict[str, Tuple[List[Tuple[str, str]], torch.Tensor]] = {}

    @staticmethod
    def lexical(
        question: str,
        schema: Dict[str, Any],
        top_tables: int = 5,
        top_columns: int = 10,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        question_tokens = set(tokenize(question))
        table_scores = []
        column_scores = []
        for table, information in schema["tables"].items():
            table_tokens = set(tokenize(table.replace("_", " ")))
            table_score = len(question_tokens & table_tokens)
            for column in information["columns"]:
                column_tokens = set(tokenize(column["name"].replace("_", " ")))
                score = len(question_tokens & column_tokens)
                column_scores.append((score, table, column["name"]))
                table_score += score * 0.25
            table_scores.append((table_score, table))

        if table_scores and max(score for score, _ in table_scores) <= 0:
            # Preserve the current method's fallback behavior when lexical
            # linking finds no evidence instead of silently dropping the
            # correct table.
            selected_tables = list(schema["tables"].keys())[:max(top_tables, 8)]
        else:
            selected_tables = [
                table for _, table in sorted(table_scores, reverse=True)[:top_tables]
            ]
        selected_columns: Dict[str, List[str]] = {table: [] for table in selected_tables}
        for _, table, column in sorted(column_scores, reverse=True):
            if table in selected_columns and len(selected_columns[table]) < top_columns:
                selected_columns[table].append(column)
        return add_foreign_key_neighbors(schema, selected_tables, selected_columns)

    def embedding(
        self,
        db_id: str,
        question: str,
        schema: Dict[str, Any],
        top_tables: int = 5,
        top_columns: int = 10,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        if db_id not in self.embedding_cache:
            descriptor_texts, descriptor_keys = SchemaCatalog.descriptors(schema)
            descriptor_vectors = self.embedder.encode(descriptor_texts)
            self.embedding_cache[db_id] = (descriptor_keys, descriptor_vectors)

        keys, vectors = self.embedding_cache[db_id]
        question_vector = self.embedder.encode([question])
        scores = torch.matmul(vectors, question_vector[0])
        ranked = torch.argsort(scores, descending=True).tolist()

        selected_tables = []
        selected_columns: Dict[str, List[str]] = {}
        for index in ranked:
            kind, name = keys[index]
            if kind == "table":
                if name not in selected_tables and len(selected_tables) < top_tables:
                    selected_tables.append(name)
                    selected_columns.setdefault(name, [])
            else:
                table = kind
                if table not in selected_tables and len(selected_tables) < top_tables:
                    selected_tables.append(table)
                    selected_columns.setdefault(table, [])
                if table in selected_columns and len(selected_columns[table]) < top_columns:
                    if name not in selected_columns[table]:
                        selected_columns[table].append(name)

            if (
                len(selected_tables) >= top_tables
                and all(len(selected_columns.get(table, [])) >= top_columns for table in selected_tables)
            ):
                break
        return add_foreign_key_neighbors(schema, selected_tables, selected_columns)


def add_foreign_key_neighbors(
    schema: Dict[str, Any],
    selected_tables: Sequence[str],
    selected_columns: Dict[str, List[str]],
) -> Tuple[List[str], Dict[str, List[str]]]:
    table_list = list(selected_tables)
    table_set = set(table_list)
    for foreign_key in schema["foreign_keys"]:
        if foreign_key["from_table"] in table_set or foreign_key["to_table"] in table_set:
            for table in [foreign_key["from_table"], foreign_key["to_table"]]:
                if table not in table_set:
                    table_set.add(table)
                    table_list.append(table)
                    selected_columns.setdefault(table, [])
            selected_columns.setdefault(foreign_key["from_table"], [])
            selected_columns.setdefault(foreign_key["to_table"], [])
            for table, column in [
                (foreign_key["from_table"], foreign_key["from_column"]),
                (foreign_key["to_table"], foreign_key["to_column"]),
            ]:
                if column not in selected_columns[table]:
                    selected_columns[table].append(column)
    return table_list, selected_columns


class DemonstrationRetriever:
    def __init__(
        self,
        training_examples: Sequence[Dict[str, Any]],
        embedder: EmbeddingEncoder,
        catalog: Optional[SchemaCatalog] = None,
        max_examples: int = 3000,
    ):
        self.examples = []
        for sample in list(training_examples)[:max_examples]:
            family = sql_family(sample.get("query", ""))
            operators = sql_operator_set(sample.get("query", ""))
            schema_terms: List[str] = []
            if catalog and sample.get("db_id"):
                try:
                    schema = catalog.load(sample.get("db_id", ""))
                    refs = extract_schema_references(sample.get("query", ""), schema)
                    schema_terms = refs["tables"] + refs["columns"]
                except Exception:
                    schema_terms = []
            self.examples.append({
                "question": sample.get("question", ""),
                "query": sample.get("query", ""),
                "db_id": sample.get("db_id", ""),
                "source": sample.get("source", "spider_training"),
                "question_tokens": set(tokenize(sample.get("question", ""))),
                "family": family,
                "operators": operators,
                "schema_terms": schema_terms,
            })
        self.embedder = embedder
        print(f"Encoding {len(self.examples)} training-only retrieval examples...")
        self.example_vectors = embedder.encode([item["question"] for item in self.examples])

    def rerank(
        self,
        scored: Sequence[Tuple[float, Dict[str, Any]]],
        question: str,
        target_schema_terms: Sequence[str],
    ) -> List[Tuple[float, Dict[str, Any]]]:
        question_ops = set(question_operator_set(question))
        predicted_family = set(question_family(question).split("+"))
        join_requested = "join" in question_ops or "possible_join" in predicted_family
        reranked = []
        for base_score, example in scored:
            example_ops = set(example.get("operators", []))
            example_family = set(str(example.get("family", "")).split("+"))
            operator_match = overlap_score(question_ops, example_ops)
            family_match = overlap_score(predicted_family, example_family)
            schema_overlap = overlap_score(target_schema_terms, example.get("schema_terms", []))
            join_penalty = 0.25 if not join_requested and "join" in example_ops else 0.0
            complexity_penalty = 0.05 * max(0, len(example_ops) - len(question_ops))
            final_score = (
                float(base_score)
                + 0.35 * operator_match
                + 0.20 * family_match
                + 0.15 * schema_overlap
                - join_penalty
                - complexity_penalty
            )
            enriched = dict(example)
            enriched["retrieval_base_score"] = round(float(base_score), 6)
            enriched["retrieval_rerank_score"] = round(final_score, 6)
            enriched["operator_match"] = round(operator_match, 4)
            enriched["family_match"] = round(family_match, 4)
            enriched["schema_overlap"] = round(schema_overlap, 4)
            enriched["join_penalty"] = round(join_penalty, 4)
            reranked.append((final_score, enriched))
        return sorted(reranked, key=lambda item: item[0], reverse=True)

    def lexical(
        self,
        question: str,
        db_id: str = "",
        k: int = 4,
        target_schema_terms: Sequence[str] = (),
    ) -> List[Dict[str, Any]]:
        question_tokens = set(tokenize(question))
        predicted_family = set(question_family(question).split("+"))
        scored = []
        for example in self.examples:
            if (
                example["db_id"] == db_id
                and example["question"].strip().lower() == question.strip().lower()
            ):
                continue
            union = len(question_tokens | example["question_tokens"]) or 1
            lexical_score = len(question_tokens & example["question_tokens"]) / union
            example_family = set(example["family"].split("+"))
            family_score = len(predicted_family & example_family) / max(1, len(predicted_family))
            scored.append((0.8 * lexical_score + 0.2 * family_score, example))
        return diverse_top_k(self.rerank(scored, question, target_schema_terms), k)

    def embedding(
        self,
        question: str,
        db_id: str = "",
        k: int = 4,
        target_schema_terms: Sequence[str] = (),
    ) -> List[Dict[str, Any]]:
        vector = self.embedder.encode([question])[0]
        scores = torch.matmul(self.example_vectors, vector)
        candidate_count = min(len(self.examples), max(20, k * 8))
        indices = torch.topk(scores, k=candidate_count).indices.tolist()
        scored = []
        for index in indices:
            example = self.examples[index]
            if (
                example["db_id"] == db_id
                and example["question"].strip().lower() == question.strip().lower()
            ):
                continue
            scored.append((float(scores[index]), example))
        return diverse_top_k(self.rerank(scored, question, target_schema_terms), k)


def diverse_top_k(
    scored_examples: Sequence[Tuple[float, Dict[str, Any]]],
    k: int,
) -> List[Dict[str, Any]]:
    """Select useful examples while limiting duplicate SQL structures."""
    selected = []
    family_counts = Counter()
    for _, example in sorted(scored_examples, key=lambda item: item[0], reverse=True):
        family = example["family"]
        if family_counts[family] >= 2 and len(selected) < k - 1:
            continue
        selected.append(example)
        family_counts[family] += 1
        if len(selected) >= k:
            break
    return selected


def build_prompt(
    question: str,
    db_id: str,
    schema_text: str,
    examples: Sequence[Dict[str, Any]],
    prompt_config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> str:
    example_text = ""
    if examples:
        blocks = []
        for index, example in enumerate(examples, 1):
            blocks.append(
                f"Example {index}:\n"
                f"Question: {example['question']}\n"
                f"SQL: {clean_sql(example['query'])}"
            )
        example_text = (
            "\n\nRetrieved examples:\n"
            "Use these examples for SQL structure and reasoning patterns only. "
            "Do not copy table names, column names, aliases, or literal values "
            "from examples unless they also appear in the relevant schema and question.\n\n"
            + "\n\n".join(blocks)
        )

    return f"""You are a SQLite Text-to-SQL translator.
Return exactly one read-only SQLite query and no explanation.

Database: {db_id}
Predicted question family: {question_family(question)}

Relevant schema:
{schema_text}{example_text}

Rules:
{format_rules(prompt_config.translation_rules)}

Question: {question}
SQL:"""


def validate_schema_references(
    sql: str,
    schema: Dict[str, Any],
    strict_schema: bool = True,
) -> Tuple[bool, str]:
    query = clean_sql(sql)
    if not query:
        return False, "empty_sql"
    if not query.lower().startswith(("select", "with")):
        return False, "not_read_only_select"
    tokens = set(tokenize(query))
    forbidden = {"alter", "attach", "create", "delete", "drop", "insert", "replace", "update"}
    if tokens & forbidden:
        return False, "forbidden_statement"

    if strict_schema:
        issues = schema_reference_issues(query, schema)
        if issues:
            return False, ";".join(issues)
    else:
        _, _, unknown_tables = table_aliases(query, schema)
        if unknown_tables:
            return False, "unknown_table:" + ",".join(unknown_tables)
    return True, "ok"


def join_risk_message(sql: str, question: str) -> str:
    query = f" {normalize_sql(sql)} "
    if " join " not in query:
        return ""
    if "possible_join" in question_family(question):
        return ""
    join_cues = [
        " both ", " together ", " corresponding ", " related ", " associated ",
        " for each ", " each ", " whose ", " with their ", " along with ",
    ]
    padded_question = f" {question.lower()} "
    if any(cue in padded_question for cue in join_cues):
        return ""
    return "join_risk:query_uses_join_without_clear_question_cue"


def lightweight_sql_parser_check(sql: str, db_path: Path) -> Tuple[bool, str, str]:
    """Check SQL structure and compile its query plan without running the query.

    Stage 1 is a tiny standard-library parser that validates balanced quotes,
    parentheses, statement count, and basic SELECT clause structure.
    Stage 2 asks SQLite to compile `EXPLAIN QUERY PLAN <sql>`, which resolves
    grammar and schema references but does not execute the SELECT.
    """
    query = clean_sql(sql)
    if not query:
        return False, "structural", "empty_sql"

    quote = None
    parentheses = 0
    semicolons = 0
    index = 0
    while index < len(query):
        character = query[index]
        if quote:
            if character == quote:
                # SQL escapes a quote by doubling it.
                if index + 1 < len(query) and query[index + 1] == quote:
                    index += 1
                else:
                    quote = None
        else:
            if character in {"'", '"', "`"}:
                quote = character
            elif character == "(":
                parentheses += 1
            elif character == ")":
                parentheses -= 1
                if parentheses < 0:
                    return False, "structural", "unmatched_closing_parenthesis"
            elif character == ";":
                semicolons += 1
        index += 1

    if quote:
        return False, "structural", "unclosed_quote"
    if parentheses:
        return False, "structural", "unbalanced_parentheses"
    if semicolons > 1 or (semicolons == 1 and not query.rstrip().endswith(";")):
        return False, "structural", "multiple_or_embedded_statements"

    normalized = normalize_sql(query)
    if not normalized.startswith(("select ", "with ")):
        return False, "structural", "not_select_statement"
    if normalized.startswith("select ") and " from " not in f" {normalized} ":
        # SQLite allows SELECT literals, but generated Text-to-SQL queries in
        # this project are expected to query the supplied database.
        return False, "structural", "missing_from_clause"
    if re.search(r"(?i)\b(select|from|where|join|on|group\s+by|order\s+by)\s*$", normalized):
        return False, "structural", "incomplete_clause"
    if re.search(r"(?i)\bselect\s*(,|from\b)", normalized):
        return False, "structural", "empty_select_list"

    connection = sqlite3.connect(str(db_path))
    try:
        cursor = connection.cursor()
        cursor.execute("EXPLAIN QUERY PLAN " + query)
        cursor.fetchall()
        return True, "query_plan", "ok"
    except Exception as error:
        return False, "query_plan", str(error)
    finally:
        connection.close()


def execute_query(sql: str, db_path: Path) -> Tuple[Optional[List[Tuple[Any, ...]]], Optional[str]]:
    connection = sqlite3.connect(str(db_path))
    try:
        cursor = connection.cursor()
        cursor.execute(sql)
        return cursor.fetchall(), None
    except Exception as error:
        return None, str(error)
    finally:
        connection.close()


def result_match(
    predicted_rows: Sequence[Tuple[Any, ...]],
    gold_rows: Sequence[Tuple[Any, ...]],
    gold_sql: str,
) -> bool:
    if " order by " in f" {normalize_sql(gold_sql)} ":
        return list(predicted_rows) == list(gold_rows)
    return Counter(map(repr, predicted_rows)) == Counter(map(repr, gold_rows))


def evaluate_prediction(
    predicted_sql: str,
    gold_sql: str,
    db_path: Path,
    schema: Optional[Dict[str, Any]] = None,
    validation_config: ValidationConfig = ValidationConfig(),
) -> Dict[str, Any]:
    predicted = clean_sql(predicted_sql)
    gold = clean_sql(gold_sql)
    references_valid = True
    reference_message = "ok"
    if schema and validation_config.strict_schema:
        references_valid, reference_message = validate_schema_references(
            predicted,
            schema,
            strict_schema=True,
        )
    parser_valid, parser_stage, parser_message = (
        lightweight_sql_parser_check(predicted, db_path)
        if references_valid
        else (False, "schema_validation", reference_message)
    )
    predicted_rows, predicted_error = (
        execute_query(predicted, db_path)
        if parser_valid
        else (None, f"{parser_stage}:{parser_message}")
    )
    gold_rows, gold_error = execute_query(gold, db_path)
    execution_match = 0
    if predicted_error is None and gold_error is None:
        execution_match = int(result_match(predicted_rows or [], gold_rows or [], gold))
    return {
        "exact_match": int(normalize_sql(predicted) == normalize_sql(gold)),
        "execution_match": execution_match,
        "valid_sql": int(predicted_error is None),
        "parser_valid": int(parser_valid),
        "parser_stage": parser_stage,
        "parser_message": parser_message,
        "predicted_error": predicted_error or "",
        "gold_error": gold_error or "",
    }


def repair_sql(
    llm: LocalCausalLLM,
    question: str,
    db_id: str,
    schema_text: str,
    failed_sql: str,
    error_message: str,
    prompt_config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> str:
    prompt = f"""Repair the following SQLite query.
Return one read-only SQLite query and no explanation.

Database: {db_id}
Schema:
{schema_text}

Question: {question}
Failed SQL: {failed_sql}
Validation or execution error: {error_message}

Rules:
{format_rules(prompt_config.repair_rules)}

Corrected SQL:"""
    return clean_sql(llm.generate(prompt, max_new_tokens=180))


def generate_with_self_healing(
    llm: LocalCausalLLM,
    prompt: str,
    question: str,
    db_id: str,
    schema: Dict[str, Any],
    schema_text: str,
    db_path: Path,
    enabled: bool,
    validation_config: ValidationConfig = ValidationConfig(),
    prompt_config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    raw_output = llm.generate(prompt)
    candidate = clean_sql(raw_output)
    attempts = []
    repair_limit = validation_config.max_repairs if enabled else 0

    for repair_index in range(repair_limit + 1):
        identifier_repairs: List[Dict[str, str]] = []
        if validation_config.strict_schema:
            repaired_candidate, identifier_repairs = repair_invalid_identifiers(
                candidate,
                schema,
            )
            candidate = repaired_candidate
        references_valid, validation_message = validate_schema_references(
            candidate,
            schema,
            strict_schema=validation_config.strict_schema,
        )
        parser_valid, parser_stage, parser_message = (
            lightweight_sql_parser_check(candidate, db_path)
            if references_valid
            else (False, "schema_validation", validation_message)
        )
        _, execution_error = (
            execute_query(candidate, db_path)
            if references_valid and parser_valid
            else (None, f"{parser_stage}:{parser_message}")
        )
        structure_message = (
            join_risk_message(candidate, question)
            if validation_config.repair_join_risk and references_valid and parser_valid
            else ""
        )
        attempts.append({
            "attempt": repair_index,
            "sql": candidate,
            "validation": validation_message,
            "parser_valid": int(parser_valid),
            "parser_stage": parser_stage,
            "parser_message": parser_message,
            "structure_message": structure_message,
            "execution_error": execution_error or "",
            "identifier_repairs": identifier_repairs,
        })
        if references_valid and parser_valid and execution_error is None and not structure_message:
            break
        if repair_index >= repair_limit:
            break
        candidate = repair_sql(
            llm,
            question,
            db_id,
            schema_text,
            candidate,
            structure_message or execution_error or validation_message,
            prompt_config=prompt_config,
        )
    return candidate, raw_output, attempts


def failure_label(predicted_sql: str, gold_sql: str, metrics: Dict[str, Any]) -> str:
    if metrics["execution_match"]:
        return "correct_execution"
    if not metrics["valid_sql"]:
        parser_stage = metrics.get("parser_stage", "")
        parser_message = metrics.get("parser_message", "").lower()
        if parser_stage == "schema_validation" and "unknown_column" in parser_message:
            return "parser_unknown_column"
        if parser_stage == "schema_validation" and (
            "unknown_table" in parser_message or "unknown_table_or_alias" in parser_message
        ):
            return "parser_unknown_table"
        if parser_stage == "schema_validation" and "unknown_identifier" in parser_message:
            return "parser_unknown_identifier"
        if parser_stage == "structural":
            return "parser_structural_rejection"
        if "no such table" in parser_message:
            return "parser_unknown_table"
        if "no such column" in parser_message:
            return "parser_unknown_column"
        error = metrics.get("predicted_error", "").lower()
        if "no such table" in error:
            return "invalid_unknown_table"
        if "no such column" in error:
            return "invalid_unknown_column"
        return "invalid_syntax_or_runtime"

    predicted = f" {normalize_sql(predicted_sql)} "
    gold = f" {normalize_sql(gold_sql)} "

    if " join " in gold and " join " not in predicted:
        return "missing_join"
    if " join " not in gold and " join " in predicted:
        return "unnecessary_join"
    if " distinct " in gold and " distinct " not in predicted:
        return "missing_distinct"
    if " distinct " not in gold and " distinct " in predicted:
        return "unnecessary_distinct"
    if " where " in gold and " where " not in predicted:
        return "missing_filter"
    if " where " not in gold and " where " in predicted:
        return "unnecessary_filter"
    if " group by " in gold and " group by " not in predicted:
        return "missing_group_by"
    if " group by " not in gold and " group by " in predicted:
        return "unnecessary_group_by"
    if " order by " in gold and " order by " not in predicted:
        return "missing_order_by"
    if " order by " not in gold and " order by " in predicted:
        return "unnecessary_order_by"
    if " desc " in gold and " desc " not in predicted:
        return "wrong_sort_direction"
    if " asc " in gold and " desc " in predicted:
        return "wrong_sort_direction"
    if " limit " not in gold and " limit " in predicted:
        return "unnecessary_limit"

    gold_has_aggregation = any(fn in gold for fn in ["count(", "avg(", "min(", "max(", "sum("])
    predicted_has_aggregation = any(
        fn in predicted for fn in ["count(", "avg(", "min(", "max(", "sum("]
    )
    if gold_has_aggregation and not predicted_has_aggregation:
        return "missing_aggregation"
    if not gold_has_aggregation and predicted_has_aggregation:
        return "unnecessary_aggregation"
    return "valid_but_wrong_semantics"


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    latencies = [float(row["latency_seconds"]) for row in rows]
    return {
        "total": total,
        "exact_match_pct": round(
            100 * sum(int(row["exact_match"]) for row in rows) / max(1, total), 2
        ),
        "execution_match_pct": round(
            100 * sum(int(row["execution_match"]) for row in rows) / max(1, total), 2
        ),
        "valid_sql_pct": round(
            100 * sum(int(row["valid_sql"]) for row in rows) / max(1, total), 2
        ),
        "parser_acceptance_pct": round(
            100 * sum(int(row["parser_valid"]) for row in rows) / max(1, total), 2
        ),
        "repair_used_pct": round(
            100 * sum(int(row["repair_count"]) > 0 for row in rows) / max(1, total), 2
        ),
        "average_latency_seconds": round(statistics.mean(latencies), 3) if latencies else 0,
        "p50_latency_seconds": round(percentile(latencies, 0.50), 3),
        "p95_latency_seconds": round(percentile(latencies, 0.95), 3),
        "failure_counts": dict(Counter(
            row["failure_label"] for row in rows if not int(row["execution_match"])
        )),
        "query_family_counts": dict(Counter(row["question_family"] for row in rows)),
        "peak_observed_process_memory_mb": max(
            [
                float(row["process_memory_mb"])
                for row in rows
                if row.get("process_memory_mb") not in ("", None)
            ]
            or [0]
        ),
    }


def summarize_grouped_rows(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key, "unknown") or "unknown"), []).append(row)
    return {
        group: summarize_rows(group_rows)
        for group, group_rows in sorted(grouped.items())
    }


def summarize_repair_transitions(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    transitions = Counter()
    repaired_transitions = Counter()
    identifier_repairs = Counter()
    for row in rows:
        transition = row.get("repair_transition") or f"{row.get('failure_label')} -> {row.get('failure_label')}"
        transitions[transition] += 1
        if int(row.get("repair_count") or 0) > 0:
            repaired_transitions[transition] += 1
        try:
            attempts = json.loads(row.get("repair_attempts", "[]"))
        except Exception:
            attempts = []
        for attempt in attempts:
            for change in attempt.get("identifier_repairs", []) or []:
                identifier_repairs[f"{change.get('kind')}:{change.get('from')}->{change.get('to')}"] += 1
    return {
        "all_transitions": dict(transitions.most_common()),
        "transitions_after_llm_repair": dict(repaired_transitions.most_common()),
        "identifier_repairs": dict(identifier_repairs.most_common()),
    }


def average_metric(rows: Sequence[Dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        try:
            values.append(float(row.get(key, 0) or 0))
        except Exception:
            pass
    return round(statistics.mean(values), 4) if values else 0.0


def summarize_schema_linking(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_mode = summarize_grouped_rows(rows, "schema_linking_method")
    return {
        "overall": {
            "avg_table_recall": average_metric(rows, "schema_table_recall"),
            "avg_table_precision": average_metric(rows, "schema_table_precision"),
            "avg_column_recall": average_metric(rows, "schema_column_recall"),
            "avg_column_precision": average_metric(rows, "schema_column_precision"),
        },
        "by_schema_linking_method": {
            method: {
                "total": metrics["total"],
                "execution_match_pct": metrics["execution_match_pct"],
                "avg_table_recall": average_metric(
                    [row for row in rows if row.get("schema_linking_method") == method],
                    "schema_table_recall",
                ),
                "avg_table_precision": average_metric(
                    [row for row in rows if row.get("schema_linking_method") == method],
                    "schema_table_precision",
                ),
                "avg_column_recall": average_metric(
                    [row for row in rows if row.get("schema_linking_method") == method],
                    "schema_column_recall",
                ),
                "avg_column_precision": average_metric(
                    [row for row in rows if row.get("schema_linking_method") == method],
                    "schema_column_precision",
                ),
            }
            for method, metrics in by_mode.items()
        },
    }


def summarize_retrieval_diagnostics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    retrieved_rows = [row for row in rows if int(row.get("retrieved_example_count") or 0) > 0]
    return {
        "rows_with_retrieval": len(retrieved_rows),
        "avg_family_match_rate": average_metric(retrieved_rows, "retrieval_family_match_rate"),
        "avg_operator_match_rate": average_metric(retrieved_rows, "retrieval_operator_match_rate"),
        "avg_same_database_rate": average_metric(retrieved_rows, "retrieval_same_database_rate"),
        "avg_schema_overlap": average_metric(retrieved_rows, "retrieval_avg_schema_overlap"),
        "avg_join_penalty": average_metric(retrieved_rows, "retrieval_avg_join_penalty"),
        "by_retrieval_method": {
            method: {
                "total": len(method_rows),
                "execution_match_pct": summarize_rows(method_rows)["execution_match_pct"],
                "avg_family_match_rate": average_metric(method_rows, "retrieval_family_match_rate"),
                "avg_operator_match_rate": average_metric(method_rows, "retrieval_operator_match_rate"),
                "avg_same_database_rate": average_metric(method_rows, "retrieval_same_database_rate"),
                "avg_schema_overlap": average_metric(method_rows, "retrieval_avg_schema_overlap"),
                "avg_join_penalty": average_metric(method_rows, "retrieval_avg_join_penalty"),
            }
            for method, method_rows in sorted(
                {
                    row.get("retrieval_method", "unknown"): [
                        item for item in retrieved_rows
                        if item.get("retrieval_method", "unknown") == row.get("retrieval_method", "unknown")
                    ]
                    for row in retrieved_rows
                }.items()
            )
        },
    }


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def retrieval_diagnostics(
    *,
    question: str,
    db_id: str,
    gold_sql: str,
    examples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    target_family = sql_family(gold_sql)
    target_ops = set(sql_operator_set(gold_sql))
    count = len(examples)
    if not examples:
        return {
            "retrieved_example_count": 0,
            "retrieval_family_match_rate": 0.0,
            "retrieval_operator_match_rate": 0.0,
            "retrieval_same_database_rate": 0.0,
            "retrieval_avg_schema_overlap": 0.0,
            "retrieval_avg_join_penalty": 0.0,
            "retrieval_question_operator_match": overlap_score(
                question_operator_set(question),
                target_ops,
            ),
        }

    family_matches = sum(int(example.get("family") == target_family) for example in examples)
    operator_scores = [
        overlap_score(target_ops, example.get("operators", []))
        for example in examples
    ]
    same_db = sum(int(example.get("db_id") == db_id) for example in examples)
    schema_overlaps = [float(example.get("schema_overlap", 0) or 0) for example in examples]
    join_penalties = [float(example.get("join_penalty", 0) or 0) for example in examples]
    return {
        "retrieved_example_count": count,
        "retrieval_family_match_rate": round(family_matches / count, 4),
        "retrieval_operator_match_rate": round(statistics.mean(operator_scores), 4),
        "retrieval_same_database_rate": round(same_db / count, 4),
        "retrieval_avg_schema_overlap": round(statistics.mean(schema_overlaps), 4),
        "retrieval_avg_join_penalty": round(statistics.mean(join_penalties), 4),
        "retrieval_question_operator_match": overlap_score(
            question_operator_set(question),
            target_ops,
        ),
    }


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["message"])
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def llm_error_analysis(
    llm: LocalCausalLLM,
    mode_name: str,
    rows: Sequence[Dict[str, Any]],
    metrics: Dict[str, Any],
    max_cases: int = 8,
    prompt_config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> str:
    failures = [row for row in rows if not int(row["execution_match"])][:max_cases]
    case_text = []
    for row in failures:
        case_text.append(
            f"Question: {row['question']}\n"
            f"Gold SQL: {row['gold_sql']}\n"
            f"Predicted SQL: {row['predicted_sql']}\n"
            f"Failure label: {row['failure_label']}\n"
            f"Error: {row['predicted_error'] or 'none'}"
        )

    prompt = f"""You are analyzing errors made by your own Text-to-SQL predictions.
The setting is {mode_name}.

Aggregate metrics:
{json.dumps(metrics, indent=2)}

Representative failed cases:
{chr(10).join(case_text)}

Write a concise technical error analysis with these headings:
{chr(10).join(f"{index}. {heading}" for index, heading in enumerate(prompt_config.analysis_headings, 1))}

Do not rewrite the SQL queries. Base conclusions only on the evidence above."""
    return llm.generate(prompt, max_new_tokens=500)


def load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_prompt_config(path: Optional[str]) -> PromptConfig:
    if not path:
        return DEFAULT_PROMPT_CONFIG
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return PromptConfig(
        translation_rules=tuple(data.get("translation_rules", DEFAULT_PROMPT_CONFIG.translation_rules)),
        repair_rules=tuple(data.get("repair_rules", DEFAULT_PROMPT_CONFIG.repair_rules)),
        analysis_headings=tuple(data.get("analysis_headings", DEFAULT_PROMPT_CONFIG.analysis_headings)),
    )


def load_training_examples(spider_root: Path) -> List[Dict[str, Any]]:
    examples = []
    for filename in ["train_spider.json", "train_others.json"]:
        path = spider_root / filename
        if path.exists():
            examples.extend(load_json(path))
    if not examples:
        raise FileNotFoundError(
            "No Spider training files found. Expected train_spider.json and/or train_others.json."
        )
    return examples


def run_embedding_comparison(
    project_root: str,
    model_id: str,
    sample_size: int = 100,
    split_file: str = "simple_dev.json",
    embedding_model_id: str = DEFAULT_EMBEDDING_MODEL,
    few_shot_k: int = 4,
    max_demo_pool: int = 3000,
    llm_analysis_enabled: bool = True,
    modes: Optional[Sequence[ExperimentMode]] = None,
    correction_bank_file: str = "correction_bank.jsonl",
    use_approved_corrections: bool = True,
    collect_pending_corrections: bool = True,
    validation_config: ValidationConfig = ValidationConfig(),
    prompt_config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> Dict[str, Any]:
    root = Path(project_root)
    spider_root = root / "data" / "spider"
    database_root = spider_root / "database"
    evaluation_samples = load_json(spider_root / split_file)[:sample_size]
    training_examples = load_training_examples(spider_root)
    correction_bank = CorrectionBank(root / "results" / correction_bank_file)
    approved_corrections = (
        correction_bank.approved_examples()
        if use_approved_corrections
        else []
    )
    if approved_corrections:
        print(
            f"Adding {len(approved_corrections)} approved correction-bank "
            "examples to the training-only retrieval pool."
        )
        training_examples.extend(approved_corrections)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_root = (
        root
        / "results"
        / f"embedding_comparison_{safe_name(model_id)}_{sample_size}_{timestamp}"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    llm = LocalCausalLLM(model_id)
    embedder = EmbeddingEncoder(embedding_model_id, device="cpu")
    catalog = SchemaCatalog(database_root)
    linker = SchemaLinker(embedder)
    retriever = DemonstrationRetriever(
        training_examples,
        embedder,
        catalog=catalog,
        max_examples=max_demo_pool,
    )

    selected_modes = list(modes or EXPERIMENT_MODES)
    comparison_rows = []
    all_summaries = {}

    for mode in selected_modes:
        print(f"\nRunning {mode.name} on {len(evaluation_samples)} samples...")
        mode_dir = output_root / mode.name
        mode_dir.mkdir(parents=True, exist_ok=True)
        rows = []

        for index, sample in enumerate(evaluation_samples, 1):
            started = time.perf_counter()
            question = sample["question"]
            db_id = sample["db_id"]
            gold_sql = sample["query"]
            schema = catalog.load(db_id)
            db_path = catalog.db_path(db_id)

            if mode.schema_linking == "embedding":
                selected_tables, selected_columns = linker.embedding(
                    db_id, question, schema
                )
            else:
                selected_tables, selected_columns = linker.lexical(question, schema)

            schema_text = SchemaCatalog.serialize_selection(
                schema,
                selected_tables,
                selected_columns,
            )
            schema_recall = schema_linking_recall(
                selected_tables,
                selected_columns,
                gold_sql,
                schema,
            )
            target_schema_terms = (
                list(selected_tables)
                + [
                    f"{table}.{column}"
                    for table, columns in selected_columns.items()
                    for column in columns
                ]
            )

            if mode.retrieval == "embedding":
                examples = retriever.embedding(
                    question,
                    db_id=db_id,
                    k=few_shot_k,
                    target_schema_terms=target_schema_terms,
                )
            elif mode.retrieval == "lexical":
                examples = retriever.lexical(
                    question,
                    db_id=db_id,
                    k=few_shot_k,
                    target_schema_terms=target_schema_terms,
                )
            else:
                examples = []
            retrieval_quality = retrieval_diagnostics(
                question=question,
                db_id=db_id,
                gold_sql=gold_sql,
                examples=examples,
            )

            prompt = build_prompt(
                question,
                db_id,
                schema_text,
                examples,
                prompt_config=prompt_config,
            )
            predicted_sql, raw_output, attempts = generate_with_self_healing(
                llm,
                prompt,
                question,
                db_id,
                schema,
                schema_text,
                db_path,
                enabled=mode.self_heal,
                validation_config=validation_config,
                prompt_config=prompt_config,
            )
            evaluation = evaluate_prediction(
                predicted_sql,
                gold_sql,
                db_path,
                schema=schema,
                validation_config=validation_config,
            )
            label = failure_label(predicted_sql, gold_sql, evaluation)
            initial_sql = attempts[0]["sql"] if attempts else predicted_sql
            initial_evaluation = evaluate_prediction(
                initial_sql,
                gold_sql,
                db_path,
                schema=schema,
                validation_config=validation_config,
            )
            initial_label = failure_label(initial_sql, gold_sql, initial_evaluation)
            repair_transition = f"{initial_label} -> {label}"
            elapsed = time.perf_counter() - started

            row = {
                "model": model_id,
                "mode": mode.name,
                "sample_index": index,
                "db_id": db_id,
                "question": question,
                "question_family": question_family(question),
                "gold_sql": gold_sql,
                "predicted_sql": predicted_sql,
                "raw_output": raw_output[:3000],
                "retrieval_method": mode.retrieval,
                "schema_linking_method": mode.schema_linking,
                "self_healing": int(mode.self_heal),
                "retrieved_examples": json.dumps(
                    [
                        {
                            "question": example["question"],
                            "sql": example["query"],
                            "db_id": example["db_id"],
                            "source": example.get("source", "spider_training"),
                            "family": example.get("family", ""),
                            "operators": example.get("operators", []),
                            "base_score": example.get("retrieval_base_score", ""),
                            "rerank_score": example.get("retrieval_rerank_score", ""),
                            "operator_match": example.get("operator_match", ""),
                            "family_match": example.get("family_match", ""),
                            "schema_overlap": example.get("schema_overlap", ""),
                            "join_penalty": example.get("join_penalty", ""),
                        }
                        for example in examples
                    ],
                    ensure_ascii=False,
                ),
                "selected_tables": json.dumps(selected_tables),
                "selected_columns": json.dumps(selected_columns),
                "repair_attempts": json.dumps(attempts, ensure_ascii=False),
                "repair_count": max(0, len(attempts) - 1),
                "exact_match": evaluation["exact_match"],
                "execution_match": evaluation["execution_match"],
                "valid_sql": evaluation["valid_sql"],
                "parser_valid": evaluation["parser_valid"],
                "parser_stage": evaluation["parser_stage"],
                "parser_message": evaluation["parser_message"],
                "predicted_error": evaluation["predicted_error"],
                "failure_label": label,
                "initial_failure_label": initial_label,
                "repair_transition": repair_transition,
                "gold_tables": json.dumps(schema_recall["gold_tables"], ensure_ascii=False),
                "gold_columns": json.dumps(schema_recall["gold_columns"], ensure_ascii=False),
                "schema_table_recall": schema_recall["table_recall"],
                "schema_table_precision": schema_recall["table_precision"],
                "schema_column_recall": schema_recall["column_recall"],
                "schema_column_precision": schema_recall["column_precision"],
                **retrieval_quality,
                "latency_seconds": round(elapsed, 3),
                "process_memory_mb": process_memory_mb() or "",
                "prompt_characters": len(prompt),
            }
            rows.append(row)
            if collect_pending_corrections and not evaluation["execution_match"]:
                correction_bank.add_pending(
                    model_id=model_id,
                    mode=mode.name,
                    db_id=db_id,
                    question=question,
                    predicted_sql=predicted_sql,
                    corrected_sql=gold_sql,
                    failure_label=label,
                    predicted_error=evaluation["predicted_error"],
                )
            print(
                f"[{mode.name} {index}/{len(evaluation_samples)}] "
                f"EX={row['execution_match']} VALID={row['valid_sql']} "
                f"FAIL={label} LAT={elapsed:.2f}s"
            )

        summary = summarize_rows(rows)
        summary.update({
            "model": model_id,
            "mode": mode.name,
            "retrieval": mode.retrieval,
            "schema_linking": mode.schema_linking,
            "self_heal": mode.self_heal,
            "sample_size": len(rows),
        })
        all_summaries[mode.name] = summary
        comparison_rows.append(summary)

        write_csv(mode_dir / "predictions.csv", rows)
        write_csv(
            mode_dir / "failed_cases.csv",
            [row for row in rows if not int(row["execution_match"])],
        )
        write_json(mode_dir / "metrics.json", summary)
        write_json(mode_dir / "metrics_by_query_family.json", summarize_grouped_rows(rows, "question_family"))
        write_json(mode_dir / "metrics_by_database.json", summarize_grouped_rows(rows, "db_id"))
        write_json(mode_dir / "repair_transitions.json", summarize_repair_transitions(rows))
        write_json(mode_dir / "schema_linking_metrics.json", summarize_schema_linking(rows))
        write_json(mode_dir / "retrieval_diagnostics.json", summarize_retrieval_diagnostics(rows))

        deterministic_analysis = {
            "mode": mode.name,
            "failure_counts": summary["failure_counts"],
            "most_common_failures": sorted(
                summary["failure_counts"].items(),
                key=lambda item: item[1],
                reverse=True,
            ),
            "recommendations": recommendations_from_failures(summary["failure_counts"]),
        }
        write_json(mode_dir / "error_analysis.json", deterministic_analysis)

        if llm_analysis_enabled:
            analysis = llm_error_analysis(
                llm,
                mode.name,
                rows,
                summary,
                prompt_config=prompt_config,
            )
            (mode_dir / "llm_error_analysis.txt").write_text(
                analysis,
                encoding="utf-8",
            )

    write_csv(output_root / "comparison.csv", comparison_rows)
    final_summary = {
        "project_root": str(root),
        "model": model_id,
        "embedding_model": embedding_model_id,
        "sample_size": len(evaluation_samples),
        "few_shot_k": few_shot_k,
        "max_demo_pool": max_demo_pool,
        "correction_bank_file": str(correction_bank.path),
        "correction_bank_stats": correction_bank.stats(),
        "approved_corrections_used": len(approved_corrections),
        "validation_config": asdict(validation_config),
        "prompt_config": asdict(prompt_config),
        "modes": [asdict(mode) for mode in selected_modes],
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "results": all_summaries,
        "output_root": str(output_root),
    }
    write_json(output_root / "summary.json", final_summary)
    write_csv(
        output_root / "correction_bank_review.csv",
        [
            entry
            for entry in correction_bank.entries
            if entry.get("status") == "pending_review"
        ],
    )

    print(f"\nAll comparison results saved to: {output_root}")
    return final_summary


def recommendations_from_failures(failure_counts: Dict[str, int]) -> List[str]:
    recommendations = []
    if failure_counts.get("parser_structural_rejection"):
        recommendations.append("Inspect malformed clauses, quotes, and parentheses rejected before execution.")
    if failure_counts.get("parser_unknown_table") or failure_counts.get("parser_unknown_column"):
        recommendations.append("Improve schema-linking recall and constrain generated identifiers.")
    if failure_counts.get("invalid_unknown_table") or failure_counts.get("invalid_unknown_column"):
        recommendations.append("Improve schema-linking recall and identifier constraints.")
    if failure_counts.get("missing_join") or failure_counts.get("unnecessary_join"):
        recommendations.append("Improve foreign-key path selection and join demonstrations.")
    if failure_counts.get("wrong_sort_direction") or failure_counts.get("missing_order_by"):
        recommendations.append("Add ordering-direction examples and explicit prompt rules.")
    if failure_counts.get("missing_filter") or failure_counts.get("unnecessary_filter"):
        recommendations.append("Improve condition extraction and value grounding.")
    if failure_counts.get("missing_aggregation") or failure_counts.get("unnecessary_aggregation"):
        recommendations.append("Improve aggregation intent classification.")
    if failure_counts.get("unnecessary_group_by") or failure_counts.get("unnecessary_limit"):
        recommendations.append("Penalize unsupported SQL clauses during validation.")
    if failure_counts.get("valid_but_wrong_semantics"):
        recommendations.append("Inspect retrieved examples and schema selection for semantic mismatch.")
    if not recommendations:
        recommendations.append("No dominant deterministic failure pattern was detected.")
    return recommendations


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run local Text-to-SQL embedding/schema-linking comparison experiments.",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root containing data/spider and results directories. Default: current directory.",
    )
    parser.add_argument(
        "--model-id",
        help="Hugging Face causal language model id, for example Qwen/Qwen2.5-0.5B-Instruct.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Number of evaluation samples to run. Default: 100.",
    )
    parser.add_argument(
        "--split-file",
        default="simple_dev.json",
        help="Spider split file under data/spider. Default: simple_dev.json.",
    )
    parser.add_argument(
        "--embedding-model-id",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Embedding model id. Default: {DEFAULT_EMBEDDING_MODEL}.",
    )
    parser.add_argument(
        "--few-shot-k",
        type=int,
        default=4,
        help="Number of demonstrations used for few-shot modes. Default: 4.",
    )
    parser.add_argument(
        "--max-demo-pool",
        type=int,
        default=3000,
        help="Maximum number of training examples encoded for retrieval. Default: 3000.",
    )
    parser.add_argument(
        "--mode",
        action="append",
        choices=[mode.name for mode in EXPERIMENT_MODES],
        help="Experiment mode to run. Repeat this option to run multiple modes. Default: all modes.",
    )
    parser.add_argument(
        "--correction-bank-file",
        default="correction_bank.jsonl",
        help="Correction bank filename inside results/. Default: correction_bank.jsonl.",
    )
    parser.add_argument(
        "--apply-correction-review",
        help=(
            "Apply a reviewed correction_bank_review.csv to the correction bank and exit. "
            "Rows with status=approved and retrieval_eligible=true become retrieval examples."
        ),
    )
    parser.add_argument(
        "--no-llm-analysis",
        action="store_true",
        help="Skip model-generated error analysis text for faster runs.",
    )
    parser.add_argument(
        "--no-approved-corrections",
        action="store_true",
        help="Do not add approved correction-bank entries to the retrieval pool.",
    )
    parser.add_argument(
        "--no-collect-pending-corrections",
        action="store_true",
        help="Do not add failed predictions to the pending correction bank.",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=2,
        help="Maximum repair attempts for self-healing modes. Default: 2.",
    )
    parser.add_argument(
        "--no-strict-schema",
        action="store_true",
        help="Disable strict table/column reference validation before execution.",
    )
    parser.add_argument(
        "--no-repair-join-risk",
        action="store_true",
        help="Do not ask self-healing modes to simplify joins that lack clear question cues.",
    )
    parser.add_argument(
        "--prompt-config-json",
        help="Optional JSON file overriding translation_rules, repair_rules, or analysis_headings.",
    )
    parser.add_argument(
        "--list-modes",
        action="store_true",
        help="Print available experiment mode names and exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_modes:
        print("Available modes:")
        for mode in EXPERIMENT_MODES:
            print(f"- {mode.name}")
        return {}

    if args.apply_correction_review:
        bank_path = Path(args.project_root) / "results" / args.correction_bank_file
        counts = apply_correction_bank_review(
            str(bank_path),
            args.apply_correction_review,
        )
        print(json.dumps(counts, indent=2, ensure_ascii=False))
        return counts

    if not args.model_id:
        parser.error("--model-id is required unless --list-modes or --apply-correction-review is used.")

    selected_modes = None
    if args.mode:
        mode_by_name = {mode.name: mode for mode in EXPERIMENT_MODES}
        selected_modes = [mode_by_name[name] for name in args.mode]

    validation_config = ValidationConfig(
        strict_schema=not args.no_strict_schema,
        repair_join_risk=not args.no_repair_join_risk,
        max_repairs=max(0, args.max_repairs),
    )
    prompt_config = load_prompt_config(args.prompt_config_json)

    return run_embedding_comparison(
        project_root=args.project_root,
        model_id=args.model_id,
        sample_size=args.sample_size,
        split_file=args.split_file,
        embedding_model_id=args.embedding_model_id,
        few_shot_k=args.few_shot_k,
        max_demo_pool=args.max_demo_pool,
        llm_analysis_enabled=not args.no_llm_analysis,
        modes=selected_modes,
        correction_bank_file=args.correction_bank_file,
        use_approved_corrections=not args.no_approved_corrections,
        collect_pending_corrections=not args.no_collect_pending_corrections,
        validation_config=validation_config,
        prompt_config=prompt_config,
    )


if __name__ == "__main__":
    main()
