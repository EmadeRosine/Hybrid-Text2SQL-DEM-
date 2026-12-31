"""Read-only SQLite validation for generated Text-to-SQL statements.

Validation compiles a single SELECT/WITH statement against the target SQLite
schema using EXPLAIN QUERY PLAN. It does not execute the user's query. A SQLite
authorizer provides a second line of defence against write/DDL/administrative
operations, including write statements hidden inside CTEs.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class SQLValidationResult:
    """Machine-readable result returned to the pipeline and repair component."""
    is_valid: bool
    is_read_only: bool
    syntax_valid: bool
    schema_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    normalized_sql: str = ""
    database_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SQLValidator:
    """Validate one read-only SQLite query against a specific database file."""

    # SQLite authorizer actions that must never be requested by generated SQL.
    _DENIED_ACTION_NAMES = (
        "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE",
        "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE", "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_CREATE_TEMP_VIEW", "SQLITE_CREATE_TRIGGER", "SQLITE_CREATE_VIEW",
        "SQLITE_DROP_INDEX", "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE", "SQLITE_DROP_TEMP_TRIGGER", "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER", "SQLITE_DROP_VIEW", "SQLITE_ALTER_TABLE",
        "SQLITE_REINDEX", "SQLITE_ANALYZE", "SQLITE_ATTACH", "SQLITE_DETACH",
        "SQLITE_PRAGMA", "SQLITE_TRANSACTION", "SQLITE_SAVEPOINT",
    )
    _DANGEROUS_FUNCTIONS = {"load_extension", "readfile", "writefile"}

    def __init__(self, *, allow_with: bool = True):
        self.allow_with = allow_with
        self._denied_actions = {
            getattr(sqlite3, name) for name in self._DENIED_ACTION_NAMES
            if hasattr(sqlite3, name)
        }
        self._function_action = getattr(sqlite3, "SQLITE_FUNCTION", None)

    @staticmethod
    def _strip_leading_comments(sql: str) -> str:
        """Remove whitespace and leading SQL comments for statement classification."""
        remaining = sql.lstrip()
        while remaining:
            if remaining.startswith("--"):
                newline = remaining.find("\n")
                if newline < 0:
                    return ""
                remaining = remaining[newline + 1:].lstrip()
                continue
            if remaining.startswith("/*"):
                end = remaining.find("*/", 2)
                if end < 0:
                    return remaining
                remaining = remaining[end + 2:].lstrip()
                continue
            break
        return remaining

    @staticmethod
    def _authorizer(action: int, arg1: Optional[str], arg2: Optional[str],
                    database: Optional[str], trigger: Optional[str],
                    denied_actions: set[int], function_action: Optional[int]) -> int:
        if action in denied_actions:
            return sqlite3.SQLITE_DENY
        if function_action is not None and action == function_action:
            function_name = (arg2 or arg1 or "").lower()
            if function_name in SQLValidator._DANGEROUS_FUNCTIONS:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def validate(self, sql: str, database_path: str | Path) -> SQLValidationResult:
        """Check SQL syntax, schema references and read-only policy.

        Args:
            sql: Model-generated SQL text. Markdown fences are not accepted.
            database_path: Path to the target Spider ``.sqlite`` database.

        Returns:
            SQLValidationResult. Invalid SQL is reported, not raised, so callers
            can pass the errors directly to the repair module.
        """
        errors: List[str] = []
        normalized = str(sql or "").strip()
        db_path = Path(database_path).expanduser()
        if not normalized:
            return SQLValidationResult(False, False, False, False,
                                       ["SQL query is empty."], normalized_sql=normalized,
                                       database_path=str(db_path))
        if "```" in normalized:
            return SQLValidationResult(False, False, False, False,
                                       ["SQL must not contain Markdown code fences."],
                                       normalized_sql=normalized, database_path=str(db_path))

        statement_head = self._strip_leading_comments(normalized)
        allowed_prefixes = ("SELECT", "WITH") if self.allow_with else ("SELECT",)
        upper_head = statement_head.upper()
        if not any(re.match(rf"^{prefix}\b", upper_head) for prefix in allowed_prefixes):
            return SQLValidationResult(
                False, False, False, False,
                ["Only a single read-only SELECT" + (" or WITH" if self.allow_with else "") + " statement is allowed."],
                normalized_sql=normalized, database_path=str(db_path),
            )
        if not db_path.is_file():
            return SQLValidationResult(False, True, False, False,
                                       [f"Database file does not exist: {db_path}"],
                                       normalized_sql=normalized, database_path=str(db_path))

        connection: Optional[sqlite3.Connection] = None
        pragma_cursor: Optional[sqlite3.Cursor] = None
        explain_cursor: Optional[sqlite3.Cursor] = None
        try:
            uri = db_path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=2.0)
            # sqlite3.Connection.execute() creates a cursor. Explicitly close
            # it: dropping the temporary cursor is not deterministic on Windows.
            pragma_cursor = connection.execute("PRAGMA query_only = ON")
            pragma_cursor.close()
            pragma_cursor = None
            connection.set_authorizer(
                lambda action, arg1, arg2, database, trigger: self._authorizer(
                    action, arg1, arg2, database, trigger,
                    self._denied_actions, self._function_action
                )
            )
            # EXPLAIN QUERY PLAN compiles and resolves names without running the query.
            # sqlite3.execute also rejects multiple SQL statements in one input.
            explain_cursor = connection.execute("EXPLAIN QUERY PLAN " + normalized)
            return SQLValidationResult(
                is_valid=True, is_read_only=True, syntax_valid=True, schema_valid=True,
                errors=[], warnings=[], normalized_sql=normalized,
                database_path=str(db_path.resolve()),
            )
        except sqlite3.ProgrammingError as exc:
            message = str(exc)
            if "one statement" in message.lower() or "multiple" in message.lower():
                errors.append("Multiple SQL statements are not allowed.")
            else:
                errors.append(f"SQL validation error: {message}")
            return SQLValidationResult(False, True, False, False, errors,
                                       normalized_sql=normalized, database_path=str(db_path))
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "not authorized" in message.lower():
                errors.append("The query contains a prohibited write, DDL, administrative operation, or unsafe function.")
                return SQLValidationResult(False, False, False, False, errors,
                                           normalized_sql=normalized, database_path=str(db_path))
            # SQLite reports unresolved tables/columns distinctly from parser errors.
            lowered = message.lower()
            schema_issue = any(term in lowered for term in (
                "no such table", "no such column", "ambiguous column", "no such function",
            ))
            syntax_issue = any(term in lowered for term in (
                "syntax error", "incomplete input", "unrecognized token", "parser stack overflow",
            ))
            errors.append(message)
            return SQLValidationResult(
                False, True, not syntax_issue, not schema_issue and not syntax_issue,
                errors, normalized_sql=normalized, database_path=str(db_path),
            )
        except (OSError, sqlite3.Error) as exc:
            errors.append(f"Could not validate SQL against database: {exc}")
            return SQLValidationResult(False, True, False, False, errors,
                                       normalized_sql=normalized, database_path=str(db_path))
        finally:
            # Explicitly finalize the prepared statement before closing the DB.
            # This avoids lingering SQLite file locks on Windows.
            if explain_cursor is not None:
                explain_cursor.close()
            if pragma_cursor is not None:
                pragma_cursor.close()
            if connection is not None:
                connection.close()
