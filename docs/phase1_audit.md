# Phase 1 — Repository audit and environment stabilization

## Scope and limitations

This audit was performed against the uploaded GitHub ZIP archive. It can inspect repository files, source syntax, declared dependencies, and expected paths. It cannot inspect the Python installation, model cache, Spider dataset, or GPU/CPU state on the user's Windows computer. Those require running `tools/phase1_environment_check.py` on that computer.

## Confirmed repository findings

- The archive contains the original notebooks, `embedding_text2sql_experiments.py`, `experiment_results.py`, `requirements.txt`, README, and historical result bundles.
- `embedding_text2sql_experiments.py` contains 2,277 lines and parses successfully with Python's AST parser.
- `experiment_results.py` also parses successfully.
- The main script imports `torch` and Hugging Face `transformers`; `psutil` is imported conditionally.
- Existing reusable modules/classes include `LocalCausalLLM`, `EmbeddingEncoder`, `SchemaCatalog`, `SchemaLinker`, `DemonstrationRetriever`, `CorrectionBank`, prompt construction, schema-reference validation, lightweight SQLite parser checks, SQL execution, repair, and Spider evaluation.
- The configured generation model in the README/examples is `Qwen/Qwen2.5-0.5B-Instruct`.
- The current implementation is an experimentation pipeline, not yet a web-ready inference service.

## Important gaps / risks to address before refactoring

1. **Dataset availability:** `data/spider/` is not present in the uploaded ZIP. `.gitignore` excludes `data/spider/`. The user reports that Spider exists locally; verify the exact directory and required files with the diagnostic script. Do not redownload unless the local copy is incomplete.
2. **Dependency reproducibility:** `requirements.txt` uses open-ended lower bounds (for example, `torch>=2.1.0` and `transformers>=4.40.0`). This can resolve to different versions over time. Do not upgrade the working environment blindly. Capture installed versions first; then create a tested lock/pinned requirements file in a later step.
3. **Local inference configuration:** `LocalCausalLLM` selects CUDA whenever `torch.cuda.is_available()` is true and otherwise CPU. It loads CPU weights as FP32 and moves the model to the selected device. It currently has no explicit low-memory quantization or configurable cache/local-files-only options. Keep the current path as the baseline; benchmark changes separately.
4. **Database safety:** current schema loading and SQL execution use ordinary SQLite connections. The production service needs read-only connections, statement allow-listing, row limits, and execution limits before exposing execution through a web API.
5. **Architecture gaps:** no dedicated complexity classifier, semantic cache, cloud adapter, FastAPI service, Express backend, or React frontend exists in this archive.
6. **Notebook preservation:** notebooks and saved result bundles should remain unchanged as research provenance. Refactoring should move reusable code incrementally and keep the legacy experiment runner available until parity tests pass.

## Phase 1 decisions

- Preserve the existing implementation and modularize incrementally.
- Keep Qwen2.5-0.5B-Instruct as the local baseline.
- Treat Spider as a local dataset; verify its actual local path before running experiments.
- Do not select a cloud model yet. A mock cloud adapter belongs to a later architecture phase.
- Do not modify or reinstall the user's Python environment until the diagnostic output has been reviewed.

## Next commands (Windows PowerShell)

From the recovered project root:

```powershell
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
python tools/phase1_environment_check.py
```

Check Spider files:

```powershell
Get-ChildItem .\data\spider
Test-Path .\data\spider\train_spider.json
Test-Path .\data\spider\tables.json
Test-Path .\data\spider\database
```

Check package versions without changing them:

```powershell
python -m pip show torch transformers accelerate sentencepiece protobuf safetensors psutil
python -m pip check
```

Check the existing experiment CLI without loading a model:

```powershell
python embedding_text2sql_experiments.py --list-modes
```

## Gate before Phase 2

Proceed only after confirming: (a) the intended Python interpreter is active, (b) imports and `pip check` are clean or known issues are documented, (c) Spider files are present at the configured path, and (d) the existing CLI lists experiment modes. Then run a separate small Qwen inference smoke test before extracting code into modules.
