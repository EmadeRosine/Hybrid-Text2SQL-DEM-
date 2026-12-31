# Prompt construction

`PromptBuilder` preserves the original SQLite prompt wording and default translation rules while supporting three schema serialization modes:

- `full`: all tables, columns, types, primary keys and foreign-key relations.
- `compact`: all tables and columns with primary-key markers, omitting data types.
- `linked`: only the tables/columns returned by `SchemaLinker`; foreign keys are shown only when both endpoint tables are selected.

Example:

```python
from app.prompting import PromptBuilder

builder = PromptBuilder()
prompt = builder.build(
    question="How many students are in each department?",
    db_id="school",
    schema=schema,
    schema_mode="linked",
    selected_tables=selected_tables,
    selected_columns=selected_columns,
    examples=training_demonstrations,
)
```

Pass only Spider training examples to `examples`. Examples explicitly marked with a non-training `source` are rejected to reduce accidental dev/test leakage. The prompt builder does not load models or embedding dependencies.
