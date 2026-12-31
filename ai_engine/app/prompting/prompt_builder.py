"""Prompt construction for the recovered Text-to-SQL research pipeline.

The default SQLite prompt and translation rules mirror the original
build_prompt() implementation. Schema serialization is selectable without
changing retrieval or model code. Only caller-supplied training demonstrations
are included; dev/test examples must never be passed to this component.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from app.retrieval.demonstration_retriever import clean_sql, question_family


@dataclass(frozen=True)
class PromptConfig:
    translation_rules: Sequence[str] = field(default_factory=lambda: (
        "Use only tables and columns shown in the schema.",
        "Do not add JOIN, GROUP BY, ORDER BY, DISTINCT, or LIMIT unless required by the question.",
        "Prefer the smallest SQL query that answers the question.",
        "When a question can be answered from one table, do not join extra tables.",
        '"oldest" or descending age requires ORDER BY age DESC.',
        '"youngest" or ascending age requires ORDER BY age ASC.',
        '"different", "distinct", or "unique" normally requires SELECT DISTINCT.',
        "Use foreign-key relations for joins.",
    ))
    dialect: str = "SQLite"
    require_read_only: bool = True
    include_question_family: bool = True


def _safe_identifier(value: Any) -> str:
    """Quote identifiers for display in prompt text (not SQL execution)."""
    return str(value).replace("\n", " ").strip()


def format_schema(
    schema: Mapping[str, Any],
    mode: str = "full",
    selected_tables: Optional[Sequence[str]] = None,
    selected_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> str:
    """Serialize schema in full, compact, or schema-linked form.

    Schema format follows SQLiteSchemaExtractor's {tables, foreign_keys} shape.
    In linked mode, selected_tables/selected_columns are normally returned by
    SchemaLinker. If omitted, an empty linked schema is returned intentionally
    rather than silently exposing the entire database.
    """
    mode = mode.lower().strip()
    if mode not in {"full", "compact", "linked"}:
        raise ValueError("mode must be one of: full, compact, linked")

    tables: Mapping[str, Any] = schema.get("tables", {})
    if mode == "linked":
        names = list(selected_tables or [])
        column_map = selected_columns or {}
    else:
        names = list(tables.keys())
        column_map = {}

    lines: List[str] = []
    included = set(names)
    for table in names:
        if table not in tables:
            continue
        info = tables[table]
        allowed = set(column_map.get(table, [])) if mode == "linked" else None
        columns = []
        for column in info.get("columns", []):
            col_name = _safe_identifier(column.get("name", ""))
            if allowed is not None and allowed and col_name not in allowed:
                continue
            if mode == "compact":
                marker = " [PK]" if column.get("primary_key") else ""
                columns.append(f"{col_name}{marker}")
            else:
                dtype = _safe_identifier(column.get("type") or "TEXT")
                marker = " PRIMARY KEY" if column.get("primary_key") else ""
                columns.append(f"{col_name} {dtype}{marker}")
        lines.append(f"{_safe_identifier(table)}({', '.join(columns)})")

    relationships = []
    for fk in schema.get("foreign_keys", []):
        source, target = fk.get("from_table"), fk.get("to_table")
        if mode == "linked" and (source not in included or target not in included):
            continue
        relationships.append(
            f"{_safe_identifier(source)}.{_safe_identifier(fk.get('from_column'))} -> "
            f"{_safe_identifier(target)}.{_safe_identifier(fk.get('to_column'))}"
        )
    if relationships:
        lines.append("Foreign keys: " + "; ".join(relationships))
    return "\n".join(lines) if lines else "No schema elements selected."


class PromptBuilder:
    """Build deterministic zero-shot and few-shot Text-to-SQL prompts."""

    def __init__(self, config: Optional[PromptConfig] = None):
        self.config = config or PromptConfig()

    @staticmethod
    def _format_examples(examples: Sequence[Mapping[str, Any]]) -> str:
        if not examples:
            return ""
        blocks = []
        for index, example in enumerate(examples, 1):
            source = str(example.get("source", "spider_training")).lower()
            if source not in {"spider_training", "train", "training", ""}:
                raise ValueError(
                    f"Few-shot example {index} is marked as non-training source: {source}"
                )
            question = str(example.get("question", "")).strip()
            query = clean_sql(example.get("query", example.get("sql", "")))
            if not question or not query:
                raise ValueError(f"Few-shot example {index} must contain question and query/sql")
            if not query.lower().startswith(("select", "with")):
                raise ValueError(f"Few-shot example {index} is not a read-only SELECT/WITH query")
            blocks.append(f"Example {index}:\nQuestion: {question}\nSQL: {query}")
        return (
            "\n\nRetrieved examples:\n"
            "Use these examples for SQL structure and reasoning patterns only. "
            "Do not copy table names, column names, aliases, or literal values "
            "from examples unless they also appear in the relevant schema and question.\n\n"
            + "\n\n".join(blocks)
        )

    def build(
        self,
        question: str,
        db_id: str,
        schema: Optional[Mapping[str, Any]] = None,
        schema_text: Optional[str] = None,
        examples: Sequence[Mapping[str, Any]] = (),
        schema_mode: str = "full",
        selected_tables: Optional[Sequence[str]] = None,
        selected_columns: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> str:
        question = re.sub(r"\s+", " ", str(question or "")).strip()
        if not question:
            raise ValueError("question must not be empty")
        if schema_text is None:
            if schema is None:
                raise ValueError("Provide schema or preformatted schema_text")
            schema_text = format_schema(schema, schema_mode, selected_tables, selected_columns)

        rules = "\n".join(f"- {rule}" for rule in self.config.translation_rules)
        read_only = "Return exactly one read-only query and no explanation." if self.config.require_read_only else "Return exactly one SQL query and no explanation."
        family_line = f"\nPredicted question family: {question_family(question)}" if self.config.include_question_family else ""
        example_text = self._format_examples(examples)
        return (
            f"You are a {self.config.dialect} Text-to-SQL translator.\n"
            f"{read_only}\n\n"
            f"Database: {db_id}{family_line}\n\n"
            f"Relevant schema:\n{schema_text}{example_text}\n\n"
            f"Rules:\n{rules}\n\n"
            f"Question: {question}\nSQL:"
        )

    def build_zero_shot(self, question: str, db_id: str, **kwargs: Any) -> str:
        return self.build(question, db_id, examples=(), **kwargs)

    def build_few_shot(
        self, question: str, db_id: str,
        examples: Sequence[Mapping[str, Any]], **kwargs: Any,
    ) -> str:
        return self.build(question, db_id, examples=examples, **kwargs)
