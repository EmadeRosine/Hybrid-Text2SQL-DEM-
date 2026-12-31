from __future__ import annotations
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
AI_ENGINE_DIR = ROOT_DIR / "ai_engine"
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

import argparse
import re
# from pathlib import Path
from typing import Any, Dict

from ai_engine.app.evaluation.evaluation_engine import EvaluationEngine
from ai_engine.app.evaluation.prediction_runner import SpiderPredictionRunner
from ai_engine.app.evaluation.report_writer import EvaluationReportWriter
from ai_engine.app.evaluation.spider_dev_loader import SpiderDevLoader, SpiderExample
from ai_engine.app.evaluation.spider_official_adapter import (
    SpiderDatabasePathResolver,
    SpiderOfficialExactMatch,
)
from ai_engine.app.execution.sql_executor import SQLExecutor
from ai_engine.app.models.local.qwen_model import QwenLocalModel
from ai_engine.app.preprocessing.text_processor import normalize_question
from ai_engine.app.prompting.prompt_builder import PromptBuilder
from ai_engine.app.repair.sql_repairer import SQLRepairer
from ai_engine.app.schema.schema_extractor import SQLiteSchemaExtractor
from ai_engine.app.validation.sql_validator import SQLValidator


def extract_sql_from_output(text: str) -> str:
    """Strip markdown fences or leading labels from raw LLM output."""
    if not text:
        return ""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def build_pipeline_fn(
    schema_extractor: SQLiteSchemaExtractor,
    prompt_builder: PromptBuilder,
    model: QwenLocalModel,
    validator: SQLValidator,
    repairer: SQLRepairer,
    db_resolver: SpiderDatabasePathResolver,
):
    """Wrap existing Modules 1–8 into a callback for SpiderPredictionRunner."""

    def pipeline_fn(example: SpiderExample) -> Dict[str, Any]:
        clean_question = normalize_question(example.question)
        schema = schema_extractor.load(example.db_id)
        schema_text = SQLiteSchemaExtractor.all_schema_text(schema)

        prompt = prompt_builder.build_zero_shot(
            question=clean_question,
            db_id=example.db_id,
            schema=schema,
        )

        gen_result = model.generate_with_metadata(prompt)
        raw_text = (
            gen_result.get("sql")
            or gen_result.get("text")
            or gen_result.get("output")
            or ""
            if isinstance(gen_result, dict)
            else str(gen_result)
        )
        pre_repair_sql = extract_sql_from_output(raw_text)

        db_path = db_resolver(example.db_id)
        validation = validator.validate(pre_repair_sql, db_path)

        repair_attempted = False
        repair_success = None
        repaired_sql = None
        final_sql = pre_repair_sql

        if not validation.is_valid:
            repair_attempted = True
            repair_result = repairer.repair(
                question=clean_question,
                schema=schema_text,
                invalid_sql=pre_repair_sql,
                validation=validation,
                database_path=db_path,
            )
            repaired_sql = repair_result.repaired_sql
            repair_success = bool(repair_result.is_valid)
            if repair_result.is_valid and repaired_sql:
                final_sql = repaired_sql

        return {
            "pre_repair_sql": pre_repair_sql,
            "repaired_sql": repaired_sql,
            "predicted_sql": final_sql,
            "repair_attempted": repair_attempted,
            "repair_success": repair_success,
            "metadata": {
                "model_id": model.model_id,
                "initial_valid": bool(validation.is_valid),
            },
        }

    return pipeline_fn


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run controlled Spider dev evaluation with existing Qwen pipeline."
    )
    parser.add_argument("--dev-json", default=r"data\spider\dev.json")
    parser.add_argument("--tables-json", default=r"data\spider\tables.json")
    parser.add_argument("--db-root", default=r"data\spider\database")
    parser.add_argument("--spider-code-dir", default=r"spider_official")
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=r"results\module10_spider_dev_20")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_jsonl = out_dir / "predictions.jsonl"
    report_json = out_dir / "evaluation_report.json"
    report_csv = out_dir / "evaluation_report.csv"

    print(f"[1/5] Loading {args.max_samples} Spider dev examples (seed={args.seed})...")
    loader = SpiderDevLoader(args.dev_json)
    examples = loader.load(max_samples=args.max_samples, seed=args.seed)
    print(f"      Loaded {len(examples)} examples.")

    print("[2/5] Initializing existing modules (schema, prompt, Qwen, validator, repairer)...")
    db_resolver = SpiderDatabasePathResolver(args.db_root)
    schema_extractor = SQLiteSchemaExtractor(args.db_root)
    prompt_builder = PromptBuilder()
    model = QwenLocalModel()
    model.load()
    validator = SQLValidator(allow_with=True)
    repairer = SQLRepairer(model=model, validator=validator)

    print("[3/5] Running predictions and saving JSONL...")
    runner = SpiderPredictionRunner(
        build_pipeline_fn(
            schema_extractor=schema_extractor,
            prompt_builder=prompt_builder,
            model=model,
            validator=validator,
            repairer=repairer,
            db_resolver=db_resolver,
        )
    )
    records = runner.run(examples, output_jsonl_path=predictions_jsonl)
    model.unload()
    print(f"      Saved {len(records)} records to {predictions_jsonl}")

    print("[4/5] Evaluating with SQLValidator, SQLExecutor, and SpiderOfficialExactMatch...")
    executor = SQLExecutor(database_root=args.db_root, validator=validator)
    spider_matcher = SpiderOfficialExactMatch(
        spider_code_dir=args.spider_code_dir,
        tables_json=args.tables_json,
    )
    def safe_spider_compare(pred_sql: str, gold_sql: str, example: Dict[str, Any]) -> bool:
        try:
            return bool(spider_matcher.compare(pred_sql, gold_sql, example))
        except Exception:
            return False

    engine = EvaluationEngine(
        sql_executor=executor,
        spider_matcher=safe_spider_compare,
        validator=validator,
        database_path_resolver=db_resolver,
    )
    eval_records = [
        {**r.to_dict(), "database_path": str(db_resolver(r.db_id))}
        for r in records
    ]
    eval_result = engine.evaluate(eval_records)

    print("[5/5] Writing JSON and CSV reports...")
    EvaluationReportWriter.write_json(eval_result, report_json)
    EvaluationReportWriter.write_csv(eval_result, report_csv)
    print(f"Done! Reports saved in: {out_dir}")


if __name__ == "__main__":
    main()