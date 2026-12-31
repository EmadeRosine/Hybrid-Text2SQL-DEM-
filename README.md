# Hybrid Text-to-SQL

This project has two separate layers:

1. A Text-to-SQL pipeline that takes a natural-language question plus database schema context and returns generated SQL plus the SQL execution result.
2. An evaluation framework that runs the pipeline over Spider examples, compares generated SQL against gold SQL, and writes experiment metrics.

## Project Layout

- `embedding_text2sql_experiments.py` - Text-to-SQL pipeline plus evaluation runner.
- `experiment_results.py` - helpers for saving predictions, metrics, failed cases, summaries, and recommendations.
- `data/spider/` - Spider dataset files and SQLite databases.
- `results/` - generated experiment outputs.
- `*.ipynb` and `notebooks/*.ipynb` - notebook experiments and analysis.
- `requirements.txt` - Python dependencies for the scripts and notebooks.

## Setup

Run these commands from the project root:

```powershell
cd C:\Users\nsahe\Desktop\HybridText2sql
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

The first experiment run may download Hugging Face models such as `Qwen/Qwen2.5-0.5B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, or `sentence-transformers/all-MiniLM-L6-v2`. Make sure you have internet access for the first run and enough disk space for model caches.

## Data Requirements

The code expects Spider data under:

```text
data/spider/
```

Important files:

- `data/spider/simple_dev.json`
- `data/spider/complex_dev.json`
- `data/spider/dev.json`
- `data/spider/train_spider.json`
- `data/spider/train_others.json`
- `data/spider/tables.json`
- `data/spider/database/<db_id>/<db_id>.sqlite`

These files are already present in this project folder.

## Text-to-SQL Pipeline

The pipeline is the production-facing part of the project. It does not use gold SQL, exact-match scores, execution-match scores, or failure labels.

Inputs:

- Natural-language question.
- Database id.
- Relevant schema text.
- SQLite database path.
- Optional retrieved examples.
- Optional self-healing setting.

Outputs:

- Generated SQL.
- Raw model output.
- SQL execution result, if the generated SQL is valid.
- Execution or validation error, if the generated SQL cannot be run.
- Repair attempts, if self-healing is enabled.

In the current code, this pipeline is implemented by composing the existing schema-linking, prompt-building, generation, validation, repair, and execution functions in `embedding_text2sql_experiments.py`.

Pipeline flow:

1. Load the target database schema.
2. Select relevant tables and columns using lexical or embedding schema linking.
3. Optionally retrieve few-shot examples.
4. Build the Text-to-SQL prompt from the question, schema, rules, and examples.
5. Generate SQL with the local language model.
6. Validate generated SQL against the actual schema.
7. Optionally repair invalid SQL or risky joins.
8. Execute valid SQL against the SQLite database.
9. Return generated SQL and query results.

Minimal Python usage:

```python
from pathlib import Path
from embedding_text2sql_experiments import (
    build_prompt,
    EmbeddingEncoder,
    execute_query,
    generate_with_self_healing,
    LocalCausalLLM,
    SchemaCatalog,
    SchemaLinker,
    validate_schema_references,
)

database_root = Path("data/spider/database")
catalog = SchemaCatalog(database_root)
schema = catalog.load("concert_singer")
db_path = catalog.db_path("concert_singer")

embedder = EmbeddingEncoder()
linker = SchemaLinker(embedder)
selected_tables, selected_columns = linker.lexical(
    "How many singers do we have?",
    schema,
)
schema_text = SchemaCatalog.serialize_selection(
    schema,
    selected_tables,
    selected_columns,
)

llm = LocalCausalLLM("Qwen/Qwen2.5-0.5B-Instruct")
prompt = build_prompt(
    question="How many singers do we have?",
    db_id="concert_singer",
    schema_text=schema_text,
    examples=[],
)

generated_sql, raw_output, repair_attempts = generate_with_self_healing(
    llm=llm,
    prompt=prompt,
    question="How many singers do we have?",
    db_id="concert_singer",
    schema=schema,
    schema_text=schema_text,
    db_path=db_path,
    enabled=False,
)

valid, validation_message = validate_schema_references(generated_sql, schema)
query_result, execution_error = (
    execute_query(generated_sql, db_path)
    if valid
    else (None, validation_message)
)

print(generated_sql)
print(query_result)
print(execution_error)
```

## Evaluation Framework

The evaluation framework is the experiment layer. It repeatedly calls the Text-to-SQL pipeline on labeled Spider examples, then compares each pipeline output with the gold SQL.

Evaluation inputs:

- Spider split file, such as `simple_dev.json`, `complex_dev.json`, or `dev.json`.
- Model id.
- Evaluation sample size.
- Retrieval mode.
- Schema-linking mode.
- Self-healing setting.
- Gold SQL from the dataset.

Evaluation outputs:

- `predictions.csv` - generated SQL, gold SQL, selected schema, repair attempts, and per-row metrics.
- `failed_cases.csv` - failed rows for inspection.
- `metrics.json` - exact match, execution match, valid SQL rate, parser acceptance rate, and failure counts.
- `comparison.csv` - side-by-side mode comparison.
- `summary.json` - run metadata, system information, prompt config, and validation config.
- `correction_bank_review.csv` - failed predictions that can be reviewed for later correction-bank use.

Important separation:

- The pipeline answers a question using schema context and returns SQL/results.
- The evaluation framework measures whether those SQL/results match the dataset gold SQL.
- Gold SQL is never needed by the pipeline. It is only used after prediction for evaluation.

## Run the Evaluation Framework

The main experiment is `run_embedding_comparison()` from `embedding_text2sql_experiments.py`. The script also provides a command-line interface, so you can change experiment settings without editing the Python file.

List available modes:

```powershell
python embedding_text2sql_experiments.py --list-modes
```

Quick  test with a small sample:

```powershell
python embedding_text2sql_experiments.py --model-id distilgpt2 --sample-size 3 --split-file simple_dev.json --no-llm-analysis
```

Qwen experiment:

```powershell
python embedding_text2sql_experiments.py --model-id Qwen/Qwen2.5-0.5B-Instruct --sample-size 50 --split-file simple_dev.json
```

TinyLlama experiment:

```powershell
python embedding_text2sql_experiments.py --model-id TinyLlama/TinyLlama-1.1B-Chat-v1.0 --sample-size 50 --split-file simple_dev.json
```

Complex split example:

```powershell
python embedding_text2sql_experiments.py --model-id Qwen/Qwen2.5-0.5B-Instruct --sample-size 25 --split-file complex_dev.json
```

Run only selected modes:

```powershell
python embedding_text2sql_experiments.py --model-id Qwen/Qwen2.5-0.5B-Instruct --sample-size 10 --mode zero_shot_embedding_schema --mode few_shot_embedding
```

Common command-line options:

- `--project-root` - project folder containing `data/spider`; defaults to the current directory.
- `--model-id` - Hugging Face generation model id.
- `--sample-size` - number of evaluation examples to run.
- `--split-file` - Spider split file, such as `simple_dev.json`, `complex_dev.json`, or `dev.json`.
- `--embedding-model-id` - embedding model used for schema linking and example retrieval.
- `--few-shot-k` - number of retrieved examples for few-shot prompts.
- `--max-demo-pool` - maximum number of training examples to encode for retrieval.
- `--mode` - experiment mode to run; repeat it for multiple modes.
- `--no-llm-analysis` - skip LLM-written error analysis to make runs faster.
- `--no-approved-corrections` - ignore approved correction-bank examples.
- `--no-collect-pending-corrections` - skip writing failed predictions to the correction bank.
- `--max-repairs` - maximum repair attempts in self-healing modes.
- `--no-strict-schema` - disable strict table/column validation before execution.
- `--no-repair-join-risk` - disable repair prompts for joins that have no clear question cue.
- `--prompt-config-json` - load translation, repair, and analysis prompt text from a JSON file.

For reproducible runs, make every important setting explicit:

```powershell
python embedding_text2sql_experiments.py --model-id Qwen/Qwen2.5-0.5B-Instruct --sample-size 367 --split-file simple_dev.json --few-shot-k 4 --max-demo-pool 3000 --max-repairs 2 --no-approved-corrections
```

Optional prompt config file format:

```json
{
  "translation_rules": [
    "Use only tables and columns shown in the schema.",
    "Prefer the smallest SQL query that answers the question."
  ],
  "repair_rules": [
    "Remove invented tables, invented columns, and unnecessary joins."
  ],
  "analysis_headings": [
    "Dominant error patterns",
    "Likely causes",
    "Recommendations"
  ]
}
```

By default, the framework runs these modes:

- `zero_shot_current_schema`
- `zero_shot_embedding_schema`
- `few_shot_current`
- `few_shot_embedding`
- `zero_shot_embedding_self_heal`
- `few_shot_embedding_self_heal`

Each run writes a timestamped folder under `results/`, for example:

```text
results/embedding_comparison_Qwen_Qwen2.5-0.5B-Instruct_50_<timestamp>/
```

## Output Files

For each mode, the experiment writes:

- `predictions.csv` - row-level generated SQL and evaluation details.
- `failed_cases.csv` - incorrect or invalid predictions.
- `metrics.json` - execution accuracy, exact match, validity, and failure counts.
- `metrics_by_query_family.json` - exact/execution/validity metrics grouped by predicted query family.
- `metrics_by_database.json` - exact/execution/validity metrics grouped by Spider database id.
- `repair_transitions.json` - counts for transitions such as `parser_unknown_column -> correct_execution`, including deterministic identifier repairs.
- `schema_linking_metrics.json` - table/column precision and recall against tables/columns referenced by the gold SQL.
- `retrieval_diagnostics.json` - few-shot retrieval quality metrics, including SQL-family match, operator match, same-database rate, schema overlap, and join penalties.
- `error_analysis.json` - deterministic failure analysis.
- `llm_error_analysis.txt` - optional model-generated analysis if enabled.

At the run root, it writes:

- `comparison.csv` - metrics for all modes side by side.
- `summary.json` - full run metadata and system information.
- `correction_bank_review.csv` - pending SQL corrections for review.

## Run the Notebooks

Start Jupyter from the project root:

```powershell
jupyter notebook
```

Then open one of the notebooks:

- `qwen_embedding_error_analysis.ipynb` - Qwen embedding comparison and analysis.
- `tinyllama_embedding_error_analysis.ipynb` - TinyLlama embedding comparison and analysis.
- `qwen_model.ipynb` - Qwen baseline and enhanced experiments.
- `TinyModel.ipynb` - TinyLlama baseline experiments.
- `distilModel.ipynb` - DistilGPT2 baseline experiments.
- `notebooks/qwenModel.ipynb` - older Qwen notebook workflow.

Run notebooks from the project root so paths like `data/spider/dev.json` resolve correctly. If a notebook has a `SAMPLE_SIZE`, `limit`, or `MODEL_ID` variable near the top, adjust it before running all cells.

## Common Notebook Calls

Several notebooks define a function like:

```python
run_experiment("simple", "zero_shot", 10)
run_experiment("simple", "few_shot", 10)
run_experiment("complex", "zero_shot", 5)
run_experiment("complex", "few_shot", 5)
```

Some enhanced notebooks define:

```python
run_enhanced_experiment("simple", "few_shot", limit=50, k_examples=4)
```

These notebook functions save their outputs through `experiment_results.py` into `results/`.

## Correction Bank Workflow

The embedding comparison can collect wrong predictions into:

```text
results/correction_bank.jsonl
```

Pending items are also exported to `correction_bank_review.csv`. Review that CSV and set:

- `status` to `approved` for high-quality corrections or `rejected` for bad ones.
- `retrieval_eligible` to `true` only when the approved correction is safe to reuse as a few-shot example.
- `corrected_sql` to the reviewed SQL you want future retrieval to use.
- `review_notes` to any reviewer comments.

Apply the reviewed CSV back to the JSONL bank:

```powershell
python embedding_text2sql_experiments.py --apply-correction-review results\embedding_comparison_Qwen_Qwen2.5-0.5B-Instruct_100_<timestamp>\correction_bank_review.csv
```

Then compare two reruns:

```powershell
python embedding_text2sql_experiments.py --model-id Qwen/Qwen2.5-0.5B-Instruct --sample-size 100 --split-file simple_dev.json
python embedding_text2sql_experiments.py --model-id Qwen/Qwen2.5-0.5B-Instruct --sample-size 100 --split-file simple_dev.json --no-approved-corrections
```

The difference between those two runs estimates whether approved corrections help. Use `--no-approved-corrections` for clean method comparisons where you want to avoid correction-bank influence.

## Performance Notes

- CPU runs work, but local language-model inference can be slow.
- A CUDA GPU will be used automatically by the generation model when available.
- Start with `sample_size=3` or `sample_size=10` before running larger experiments.
- Set `llm_analysis_enabled=False` for faster runs when you only need metrics.

## Troubleshooting

If imports fail, confirm the virtual environment is active and rerun:

```powershell
pip install -r requirements.txt
```

If a model fails to download, check internet access and the Hugging Face model name.

If a database error appears, verify the matching SQLite file exists at:

```text
data/spider/database/<db_id>/<db_id>.sqlite
```




## Phase 1 audit additions

A non-destructive environment/repository diagnostic is available at `tools/phase1_environment_check.py`. Run it from the project root with `python tools/phase1_environment_check.py`. See `docs/phase1_audit.md` for the findings and next-step commands. The diagnostic does not install packages, download models, or alter datasets.


### Windows SQLite resource cleanup correction

The SQL validator and execution engine explicitly close cursors created by `PRAGMA query_only = ON`, as well as query cursors and database connections. This avoids retaining SQLite file handles on Windows and allows temporary database files to be deleted reliably after tests.
