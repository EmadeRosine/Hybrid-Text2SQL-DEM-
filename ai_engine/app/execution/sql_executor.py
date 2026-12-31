"""Resource-bounded, read-only execution for generated SQLite Text-to-SQL."""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.validation import SQLValidator


@dataclass
class SQLExecutionResult:
    """Structured outcome of one SQL execution."""
    success: bool
    db_id: str
    columns: List[str] = field(default_factory=list)
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["rows"] = [list(row) for row in self.rows]
        return result


class SQLExecutor:
    """Execute one validated SELECT/WITH against a Spider SQLite database.

    Spider database layout is expected to be ``root/db_id/db_id.sqlite``.
    The connection is opened in SQLite read-only URI mode, a SQLite authorizer
    blocks writes/DDL/admin operations, and a progress handler enforces a
    wall-clock query deadline. At most ``max_rows`` rows are returned.
    """

    _DENIED_ACTION_NAMES = SQLValidator._DENIED_ACTION_NAMES
    _DANGEROUS_FUNCTIONS = SQLValidator._DANGEROUS_FUNCTIONS
    _DB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

    def __init__(
        self,
        database_root: str | Path,
        *,
        max_rows: int = 1000,
        timeout_seconds: float = 5.0,
        validator: Optional[SQLValidator] = None,
        progress_steps: int = 1000,
    ) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be at least 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        if progress_steps < 1:
            raise ValueError("progress_steps must be at least 1")
        self.database_root = Path(database_root).expanduser().resolve()
        self.max_rows = int(max_rows)
        self.timeout_seconds = float(timeout_seconds)
        self.validator = validator or SQLValidator()
        self.progress_steps = int(progress_steps)
        self._denied_actions = {
            getattr(sqlite3, name) for name in self._DENIED_ACTION_NAMES
            if hasattr(sqlite3, name)
        }
        self._function_action = getattr(sqlite3, "SQLITE_FUNCTION", None)

    def resolve_database(self, db_id: str) -> Path:
        """Resolve a Spider db_id without allowing traversal or symlink escape."""
        if not isinstance(db_id, str) or not self._DB_ID_PATTERN.fullmatch(db_id):
            raise ValueError("Invalid db_id. Use only letters, numbers, underscores, and hyphens.")
        candidate = (self.database_root / db_id / f"{db_id}.sqlite").resolve()
        try:
            candidate.relative_to(self.database_root)
        except ValueError as exc:
            raise ValueError("Resolved database path is outside the configured database root.") from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Spider database not found for db_id '{db_id}': {candidate}")
        return candidate

    @staticmethod
    def _authorizer(action: int, arg1: Optional[str], arg2: Optional[str],
                    database: Optional[str], trigger: Optional[str],
                    denied_actions: set[int], function_action: Optional[int]) -> int:
        if action in denied_actions:
            return sqlite3.SQLITE_DENY
        if function_action is not None and action == function_action:
            function_name = (arg2 or arg1 or "").lower()
            if function_name in SQLExecutor._DANGEROUS_FUNCTIONS:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def execute(self, sql: str, db_id: str) -> SQLExecutionResult:
        """Validate and execute SQL; return errors as data rather than raising."""
        started = time.perf_counter()
        try:
            database_path = self.resolve_database(db_id)
        except (ValueError, FileNotFoundError, OSError) as exc:
            return SQLExecutionResult(False, str(db_id), error=str(exc),
                                      execution_seconds=time.perf_counter() - started)

        validation = self.validator.validate(sql, database_path)
        if not validation.is_valid:
            return SQLExecutionResult(
                False, db_id, error="SQL validation failed: " + "; ".join(validation.errors),
                execution_seconds=time.perf_counter() - started,
            )

        connection: Optional[sqlite3.Connection] = None
        pragma_cursor: Optional[sqlite3.Cursor] = None
        cursor: Optional[sqlite3.Cursor] = None
        try:
            uri = database_path.as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=1.0)
            # query_only is additional defence; the authorizer remains authoritative.
            # Close the PRAGMA cursor explicitly to release Windows file handles.
            pragma_cursor = connection.execute("PRAGMA query_only = ON")
            pragma_cursor.close()
            pragma_cursor = None
            connection.set_authorizer(
                lambda action, arg1, arg2, database, trigger: self._authorizer(
                    action, arg1, arg2, database, trigger,
                    self._denied_actions, self._function_action,
                )
            )
            deadline = time.perf_counter() + self.timeout_seconds
            connection.set_progress_handler(
                lambda: 1 if time.perf_counter() >= deadline else 0,
                self.progress_steps,
            )
            cursor = connection.execute(validation.normalized_sql)
            columns = [description[0] for description in (cursor.description or [])]
            fetched = cursor.fetchmany(self.max_rows + 1)
            truncated = len(fetched) > self.max_rows
            rows = [tuple(row) for row in fetched[:self.max_rows]]
            elapsed = time.perf_counter() - started
            return SQLExecutionResult(
                True, db_id, columns=columns, rows=rows, row_count=len(rows),
                truncated=truncated, execution_seconds=elapsed,
            )
        except sqlite3.OperationalError as exc:
            message = str(exc)
            if "interrupted" in message.lower():
                message = f"Query exceeded the {self.timeout_seconds:g}-second execution time limit."
            return SQLExecutionResult(False, db_id, error=message,
                                      execution_seconds=time.perf_counter() - started)
        except sqlite3.DatabaseError as exc:
            return SQLExecutionResult(False, db_id, error=f"SQL execution failed: {exc}",
                                      execution_seconds=time.perf_counter() - started)
        except (OSError, ValueError) as exc:
            return SQLExecutionResult(False, db_id, error=f"Could not execute SQL: {exc}",
                                      execution_seconds=time.perf_counter() - started)
        finally:
            # Finalize active SELECT statement before releasing the database file.
            if cursor is not None:
                cursor.close()
            if pragma_cursor is not None:
                pragma_cursor.close()
            if connection is not None:
                connection.close()
