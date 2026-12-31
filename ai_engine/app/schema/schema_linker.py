"""Schema linking extracted from the recovered research implementation.

The lexical algorithm and embedding-ranking behavior intentionally follow the
original SchemaLinker so existing experiments remain comparable.
"""
from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Protocol

STOPWORDS = {
    "a", "an", "and", "are", "all", "by", "do", "does", "for", "from",
    "give", "how", "in", "is", "list", "of", "on", "show", "that", "the",
    "to", "what", "where", "which", "who", "with",
}


def tokenize(text: Any) -> List[str]:
    """Use the same token pattern and stopword list as the original project."""
    return [
        token for token in re.findall(
            r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?", str(text).lower()
        ) if token not in STOPWORDS
    ]


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> Any: ...


def add_foreign_key_neighbors(
    schema: Dict[str, Any],
    selected_tables: Sequence[str],
    selected_columns: Dict[str, List[str]],
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Include directly related tables and their join-key columns."""
    table_list = list(selected_tables)
    table_set = set(table_list)
    for foreign_key in schema.get("foreign_keys", []):
        if foreign_key["from_table"] in table_set or foreign_key["to_table"] in table_set:
            for table in (foreign_key["from_table"], foreign_key["to_table"]):
                if table not in table_set:
                    table_set.add(table)
                    table_list.append(table)
                    selected_columns.setdefault(table, [])
            selected_columns.setdefault(foreign_key["from_table"], [])
            selected_columns.setdefault(foreign_key["to_table"], [])
            for table, column in (
                (foreign_key["from_table"], foreign_key["from_column"]),
                (foreign_key["to_table"], foreign_key["to_column"]),
            ):
                if column not in selected_columns[table]:
                    selected_columns[table].append(column)
    return table_list, selected_columns


class SchemaLinker:
    """Select relevant schema tables/columns using lexical or embedding scores."""

    def __init__(self, embedder: Optional[Encoder] = None):
        self.embedder = embedder
        self.embedding_cache: Dict[str, Tuple[List[Tuple[str, str]], Any]] = {}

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

        # Preserve original fallback: when no lexical evidence exists, retain
        # a broad table candidate set instead of returning an empty schema.
        if table_scores and max(score for score, _ in table_scores) <= 0:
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
        if self.embedder is None:
            raise RuntimeError("Embedding schema linking requires an initialized embedder.")
        if db_id not in self.embedding_cache:
            descriptors, keys = self._descriptors(schema)
            vectors = self.embedder.encode(descriptors)
            self.embedding_cache[db_id] = (keys, vectors)

        keys, vectors = self.embedding_cache[db_id]
        question_vector = self.embedder.encode([question])[0]
        # Keep tensor operations compatible with the original PyTorch encoder,
        # while allowing tests to use simple list-like fake encoders.
        try:
            import torch
            scores = torch.matmul(vectors, question_vector)
            ranked = torch.argsort(scores, descending=True).tolist()
        except (ImportError, TypeError, AttributeError):
            import math
            def cosine(a, b):
                aa, bb = list(a), list(b)
                denom = math.sqrt(sum(x*x for x in aa) * sum(x*x for x in bb)) or 1.0
                return sum(x*y for x, y in zip(aa, bb)) / denom
            ranked = sorted(range(len(vectors)), key=lambda i: cosine(vectors[i], question_vector), reverse=True)

        selected_tables: List[str] = []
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
            if (len(selected_tables) >= top_tables and selected_tables and
                all(len(selected_columns.get(table, [])) >= top_columns for table in selected_tables)):
                break
        return add_foreign_key_neighbors(schema, selected_tables, selected_columns)

    @staticmethod
    def _descriptors(schema: Dict[str, Any]) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Mirror SchemaCatalog.descriptors without importing the monolith."""
        texts: List[str] = []
        keys: List[Tuple[str, str]] = []
        for table, information in schema["tables"].items():
            texts.append(f"table {table}")
            keys.append(("table", table))
            for column in information["columns"]:
                name = column["name"]
                texts.append(f"table {table} column {name} type {column.get('type', 'TEXT')}")
                keys.append((table, name))
        return texts, keys


def closest_name(name: str, candidates: Sequence[str], cutoff: float = 0.82) -> Optional[str]:
    """Retain the original identifier-name matching helper."""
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
