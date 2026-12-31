from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict
import traceback
import uvicorn
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
AI_ENGINE_ROOT = PROJECT_ROOT / "ai_engine"
if str(AI_ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_ROOT))

from ai_engine.app.api.main import create_app
from ai_engine.app.models.cloud.colab_client import ColabCloudClient
from ai_engine.app.models.local.qwen_model import QwenLocalModel
from ai_engine.app.prompting.prompt_builder import PromptBuilder
from ai_engine.app.repair.sql_repairer import SQLRepairer
from ai_engine.app.routing.complexity_classifier import QueryComplexityClassifier
from ai_engine.app.routing.hybrid_router import HybridQueryRouter
from ai_engine.app.schema.schema_extractor import SQLiteSchemaExtractor
from ai_engine.app.validation.sql_validator import SQLValidator

load_dotenv()

SPIDER_DB_ROOT = PROJECT_ROOT / "data" / "spider" / "database"

CLOUD_ENDPOINT_URL = os.getenv("CLOUD_ENDPOINT_URL", "").strip()
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "").strip() or None
HOST = os.getenv("AI_ENGINE_HOST", "127.0.0.1")
PORT = int(os.getenv("AI_ENGINE_PORT", "8000"))


def _resolve_db_path(db_id: str) -> Path:
    return SPIDER_DB_ROOT / db_id / f"{db_id}.sqlite"

import re

import re

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which",
    "who", "where", "when", "how", "many", "much", "show", "list", "find",
    "give", "all", "are", "was", "were", "have", "has", "names", "name",
    "their", "thier", "of", "in", "to", "by", "on", "is", "at", "as",
}

def _stem(word: str) -> str:
    """Simple plural stripping so 'students' matches 'student' and 'departments' matches 'department'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word

def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(w) for w in words if len(w) > 1 and w not in STOPWORDS}

def auto_select_db_id(question: str, schema_extractor: SQLiteSchemaExtractor) -> str:
    """Pick the Spider database whose name, tables, and columns best match the question."""
    q_tokens = _tokenize(question)
    if not q_tokens:
        return "concert_singer"

    best_db = "concert_singer"
    best_score = -1.0

    if not SPIDER_DB_ROOT.exists():
        return best_db

    for db_dir in SPIDER_DB_ROOT.iterdir():
        if not db_dir.is_dir():
            continue
        db_id = db_dir.name
        db_path = _resolve_db_path(db_id)
        if not db_path.exists():
            continue

        try:
            schema = schema_extractor.load(db_id)
            db_tokens = _tokenize(db_id.replace("_", " "))

            # Extract table names and column names separately
            tables = schema.get("tables", []) if isinstance(schema, dict) else []
            table_tokens: set[str] = set()
            col_tokens: set[str] = set()

            for t in tables:
                if isinstance(t, dict):
                    table_tokens |= _tokenize(t.get("name", "").replace("_", " "))
                    for c in t.get("columns", []):
                        col_name = c.get("name", "") if isinstance(c, dict) else str(c)
                        col_tokens |= _tokenize(col_name.replace("_", " "))

            # Fallback if schema dict has a different structure
            if not table_tokens and not col_tokens:
                col_tokens = _tokenize(schema_extractor.all_schema_text(schema))

            # Strong weight for database name & table name matches
            score = (
                len(q_tokens & db_tokens) * 5.0
                + len(q_tokens & table_tokens) * 4.0
                + len(q_tokens & col_tokens) * 1.5
            )

            # Bonus if ALL question keywords are covered by this database
            all_db_tokens = db_tokens | table_tokens | col_tokens
            coverage = len(q_tokens & all_db_tokens) / len(q_tokens)
            score += coverage * 10.0

            if score > best_score:
                best_score = score
                best_db = db_id
        except Exception:
            continue

    print(f"[auto_select_db_id] Selected '{best_db}' (score={best_score:.1f}) for: {question}")
    return best_db


def build_app():
    print("[1/4] Initializing local components (schema, prompt, validator)...")
    schema_extractor = SQLiteSchemaExtractor(database_root=SPIDER_DB_ROOT)
    prompt_builder = PromptBuilder()
    validator = SQLValidator()

    print("[2/4] Loading local Qwen model (this takes a few seconds on CPU)...")
    local_model = QwenLocalModel()
    repairer = SQLRepairer(model=local_model)

    def local_fn(question: str, db_id: str) -> Dict[str, Any]:
        try:
            if not db_id or db_id.strip().lower() == "auto":
                db_id = auto_select_db_id(question, schema_extractor)
            db_path = _resolve_db_path(db_id)
            schema = schema_extractor.load(db_id)
            schema_text = schema_extractor.all_schema_text(schema)
            prompt = prompt_builder.build(question=question, schema=schema, db_id=db_id)
            raw_sql = local_model.generate(prompt)

            validation = validator.validate(raw_sql, db_path)
            repaired_sql = raw_sql
            repair_attempted = False
            repair_success = False

            if not getattr(validation, "is_valid", False):
                repair_attempted = True
                validation_errors = (
                    getattr(validation, "errors", None)
                    or ([validation.error] if getattr(validation, "error", None) else None)
                    or [str(validation)]
                )
                repair_result = repairer.repair(
                    question=question,
                    schema=schema_text,
                    invalid_sql=raw_sql,
                    validation=validation_errors,
                    database_path=db_path,
                )
                repaired_sql = getattr(repair_result, "repaired_sql", None) or raw_sql
                recheck = validator.validate(repaired_sql, db_path)
                repair_success = bool(getattr(recheck, "is_valid", False))

            return {
            "db_id": db_id,
            "predicted_sql": repaired_sql,
            "pre_repair_sql": raw_sql,
            "repaired_sql": repaired_sql,
            "repair_attempted": repair_attempted,
            "repair_success": repair_success,
        }
        except Exception:
            traceback.print_exc()
            raise

    print("[3/4] Configuring cloud client...")
    cloud_client = None
    if CLOUD_ENDPOINT_URL:
        cloud_client = ColabCloudClient(
            endpoint_url=CLOUD_ENDPOINT_URL,
            api_key=CLOUD_API_KEY,
            timeout_seconds=45.0,
        )
        print(f"      Cloud endpoint enabled: {CLOUD_ENDPOINT_URL}")
    else:
        print("      CLOUD_ENDPOINT_URL not set — running local-only mode.")

    def cloud_fn(question: str, db_id: str) -> Dict[str, Any]:
        if not db_id or db_id.strip().lower() == "auto":
                db_id = auto_select_db_id(question, schema_extractor)
    
        db_path = _resolve_db_path(db_id)
        if db_path.exists():
            schema = schema_extractor.load(db_id)
            schema_text = schema_extractor.all_schema_text(schema)
        else:
            schema_text = None
        return cloud_client.generate(question, db_id, schema_text=schema_text)  # type: ignore[union-attr]

    print("[4/4] Building HybridQueryRouter and FastAPI app...")
    router = HybridQueryRouter(
        local_fn=local_fn,
        cloud_fn=cloud_fn if cloud_client is not None else None,
        classifier=QueryComplexityClassifier(),
        enable_cloud_fallback=True,
        cloud_available=cloud_client is not None,
    )
    return create_app(router=router)


app = build_app()

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)