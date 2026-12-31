"""SQLite schema extraction compatible with the recovered Spider pipeline."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


class SchemaExtractionError(RuntimeError):
    """Raised when a database schema cannot be inspected."""


class SQLiteSchemaExtractor:
    """Extract tables, columns, primary keys and foreign keys from SQLite.

    Output structure intentionally matches the existing SchemaCatalog.load()
    structure so the recovered schema-linking and prompt code can consume it.
    """

    def __init__(self, database_root: Path | str):
        self.database_root = Path(database_root)
        self.cache: Dict[str, Dict[str, Any]] = {}

    def db_path(self, db_id: str) -> Path:
        return self.database_root / db_id / f"{db_id}.sqlite"

    def load(self, db_id: str, *, use_cache: bool = True) -> Dict[str, Any]:
        if use_cache and db_id in self.cache:
            return self.cache[db_id]

        db_path = self.db_path(db_id)
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database for '{db_id}' was not found: {db_path}")

        connection = None
        try:
            # URI read-only mode avoids accidental database modification during inspection.
            uri = db_path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True)
            cursor = connection.cursor()
            cursor.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            table_names = [row[0] for row in cursor.fetchall()]
            schema: Dict[str, Any] = {"tables": {}, "foreign_keys": []}

            for table in table_names:
                quoted_table = '"' + table.replace('"', '""') + '"'
                cursor.execute(f"PRAGMA table_info({quoted_table})")
                columns = []
                for _, name, dtype, _, _, primary_key in cursor.fetchall():
                    columns.append({
                        "name": name,
                        "type": dtype or "TEXT",
                        "primary_key": bool(primary_key),
                    })

                cursor.execute(f"PRAGMA foreign_key_list({quoted_table})")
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

            if use_cache:
                self.cache[db_id] = schema
            return schema
        except (sqlite3.Error, OSError) as exc:
            raise SchemaExtractionError(
                f"Could not extract schema for database '{db_id}' at '{db_path}': {exc}"
            ) from exc
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def all_schema_text(schema: Dict[str, Any]) -> str:
        lines = []
        for table, information in schema.get("tables", {}).items():
            columns = []
            for column in information.get("columns", []):
                marker = " primary key" if column.get("primary_key") else ""
                columns.append(f"{column['name']} {column.get('type') or 'TEXT'}{marker}")
            lines.append(f"Table {table}: " + ", ".join(columns))

        foreign_keys = schema.get("foreign_keys", [])
        if foreign_keys:
            relations = [
                f"{fk['from_table']}.{fk['from_column']} -> "
                f"{fk['to_table']}.{fk['to_column']}"
                for fk in foreign_keys
            ]
            lines.append("Foreign keys: " + "; ".join(relations))
        return "\n".join(lines)

    @staticmethod
    def descriptors(schema: Dict[str, Any]) -> Tuple[List[str], List[Tuple[str, str]]]:
        texts: List[str] = []
        keys: List[Tuple[str, str]] = []
        for table, information in schema.get("tables", {}).items():
            column_names = " ".join(column["name"] for column in information.get("columns", []))
            texts.append(f"table {table} columns {column_names}")
            keys.append(("table", table))
            for column in information.get("columns", []):
                texts.append(
                    f"table {table} column {column['name']} type {column.get('type') or 'TEXT'}"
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
            if table not in schema.get("tables", {}):
                continue
            allowed_columns = set(selected_columns.get(table, []))
            columns = []
            for column in schema["tables"][table].get("columns", []):
                if allowed_columns and column["name"] not in allowed_columns:
                    continue
                marker = " primary key" if column.get("primary_key") else ""
                columns.append(f"{column['name']} {column.get('type') or 'TEXT'}{marker}")
            lines.append(f"Table {table}: " + ", ".join(columns))

        relations = []
        for fk in schema.get("foreign_keys", []):
            if fk["from_table"] in selected_table_set and fk["to_table"] in selected_table_set:
                relations.append(
                    f"{fk['from_table']}.{fk['from_column']} -> "
                    f"{fk['to_table']}.{fk['to_column']}"
                )
        if relations:
            lines.append("Foreign keys: " + "; ".join(relations))
        return "\n".join(lines)
