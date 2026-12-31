# AI Engine (incremental migration)

This package is being introduced alongside the original research script. The first
migration extracts text preprocessing and SQLite schema extraction while preserving
the original data structures and tokenization policy.

## Run foundation tests

From the `ai_engine` directory:

```powershell
python -m unittest discover -s tests -v
```

No additional third-party dependency is required for these two modules.

## Compatibility notes

- `preprocessing.text_processor.tokenize()` preserves the legacy tokenization and
  stopword behavior from `embedding_text2sql_experiments.py`.
- `schema.SQLiteSchemaExtractor.load(db_id)` returns the same `{tables, foreign_keys}`
  shape used by the legacy `SchemaCatalog`.
- SQLite schema inspection uses a read-only connection.
- The original script and notebooks remain unchanged in this migration step.


## Phase 2 – Schema linking

`app/schema/schema_linker.py` extracts the lexical and embedding schema selection
logic from the recovered research script. The lexical path uses the original
token pattern, stopword set, scoring weights, broad fallback, and foreign-key
neighbor expansion. The embedding path accepts the existing embedding encoder
through dependency injection, so the model is not loaded when importing this module.

Run tests from `ai_engine` with:

```powershell
python -m unittest discover -s tests -v
```

## Phase 2 – Demonstration retrieval

`app/retrieval/demonstration_retriever.py` migrates the recovered research
retrieval logic into an independently testable component. It supports lexical
and embedding-based retrieval, SQL-family/operator reranking, optional
schema-term overlap, same-database exact-question exclusion, and diversity
selection. The embedding model is injected through an object exposing
`encode(list[str])`; importing the module does not download or initialize a model.

Only Spider **training** examples should be passed to this retriever. Do not add
dev/test examples to the demonstration pool. To enable schema-aware reranking,
pass the existing schema catalog and the original SQL schema-reference
extractor as `catalog=` and `schema_reference_extractor=`.

Run the complete current test suite from `ai_engine/`:

```powershell
python -m unittest discover -s tests -v
```


## Prompt construction milestone

The `app/prompting/` package now provides `PromptBuilder` and `format_schema()` for full, compact, and schema-linked representations. Run the complete test suite with `python -m unittest discover -s tests -v` from this directory.


## Qwen local inference

See `app/models/local/README.md`. Run tests with `python -m unittest discover -s tests -v`.


## Phase 2 – SQL validation

`app/validation/sql_validator.py` validates a single read-only SQLite `SELECT`/`WITH` statement against a target database. It uses SQLite's query planner to compile and resolve tables/columns without executing the generated query, opens the database in read-only mode, and applies an authorizer to reject writes, DDL, administrative operations, and selected unsafe file/extension functions. Results are returned as `SQLValidationResult` and can be serialized with `.to_dict()`.

Example (run from `ai_engine/`):

```python
from app.validation import SQLValidator

validator = SQLValidator()
result = validator.validate(
    "SELECT name FROM student",
    r"C:\path\to\spider\database\database.sqlite",
)
print(result.to_dict())
```

Run the complete test suite from `ai_engine/`:

```powershell
python -m unittest discover -s tests -v
```

Validation checks SQL syntax and schema resolution; it does not prove that the SQL answers the natural-language question correctly. Execution Match remains a separate evaluation step.


## Phase 2 – SQL repair

`app/repair/sql_repairer.py` provides a model-agnostic, single-attempt SQL repair component. It accepts the original natural-language question, schema text, invalid SQL, validator errors, and target SQLite database path. It asks the configured model for one read-only SQLite `SELECT`/`WITH` candidate, then validates that candidate using `SQLValidator`. It does not execute SQL and does not retry automatically.

Example (run from `ai_engine/`):

```python
from app.models.local import QwenLocalModel
from app.repair import SQLRepairer
from app.validation import SQLValidator

model = QwenLocalModel()
validator = SQLValidator()
initial = validator.validate(
    "SELECT email FROM student",
    r"C:\path\to\spider\database\database.sqlite",
)
repairer = SQLRepairer(model=model, validator=validator)
result = repairer.repair(
    question="List all student names",
    schema="student(id, name, department_id)",
    invalid_sql="SELECT email FROM student",
    validation=initial,
    database_path=r"C:\path\to\spider\database\database.sqlite",
)
print(result.to_dict())
```

Run the full test suite from `ai_engine/` with `python -m unittest discover -s tests -v`. The repair module makes one generation call at most; even a repaired candidate is only validated, not executed.


## Phase 2 – SQL execution engine

`app/execution/sql_executor.py` implements bounded, read-only execution for
Spider SQLite databases. Configure it with the Spider `database/` directory;
for a `db_id` such as `concert_singer`, it resolves
`database/concert_singer/concert_singer.sqlite` safely. It rejects path traversal,
validates SQL against the selected database before execution, opens SQLite in
read-only mode, applies an authorizer against writes/DDL/administrative actions,
limits returned rows, and uses a SQLite progress handler to enforce a query
execution deadline.

Example (run from `ai_engine/`):

```python
from app.execution import SQLExecutor

executor = SQLExecutor(
    database_root=r"C:\path\to\spider\database",
    max_rows=1000,
    timeout_seconds=5.0,
)
result = executor.execute(
    "SELECT name FROM singer ORDER BY name",
    db_id="concert_singer",
)
print(result.to_dict())
```

`SQLExecutionResult` includes success status, column names, returned rows,
returned row count, truncation status, elapsed execution time, and an error when
execution fails. `row_count` is the number of rows returned (never more than
`max_rows`); `truncated=True` indicates at least one additional row existed.
The timeout applies to SQLite virtual-machine execution and is approximate at
the configured progress-handler interval. It is separate from the database
connection lock timeout.

Run the complete test suite from `ai_engine/`:

```powershell
python -m unittest discover -s tests -v
```


### Windows compatibility note

SQLite cursors must be explicitly closed before their connections. The validator and executor close PRAGMA and query cursors in cleanup paths to avoid Windows file-lock errors.
