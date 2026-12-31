"""Single-attempt, validation-guided repair for generated Text-to-SQL.

The repairer is deliberately model-agnostic: it accepts an object exposing
``generate(prompt)`` (including QwenLocalModel). It never executes SQL. The
candidate is checked with SQLValidator after generation.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from app.validation import SQLValidationResult, SQLValidator


@dataclass
class SQLRepairResult:
    """Outcome of one repair attempt, suitable for pipeline logging."""
    success: bool
    repaired_sql: Optional[str]
    attempts: int
    initial_errors: List[str] = field(default_factory=list)
    final_errors: List[str] = field(default_factory=list)
    validation: Optional[Dict[str, Any]] = None
    model_metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SQLRepairer:
    """Ask a language model for one corrected SQL candidate, then validate it."""

    def __init__(self, model: Any, validator: Optional[SQLValidator] = None,
                 max_new_tokens: int = 220):
        if model is None or not callable(getattr(model, "generate", None)):
            raise TypeError("model must expose a callable generate(prompt) method")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.model = model
        self.validator = validator or SQLValidator()
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def _errors(validation: Union[SQLValidationResult, Mapping[str, Any], Sequence[str], str, None]) -> List[str]:
        if validation is None:
            return ["The previous SQL candidate was not accepted by validation."]
        if isinstance(validation, SQLValidationResult):
            return list(validation.errors)
        if isinstance(validation, Mapping):
            errors = validation.get("errors", [])
            return [str(x) for x in errors] if isinstance(errors, (list, tuple)) else [str(errors)]
        if isinstance(validation, str):
            return [validation]
        return [str(x) for x in validation]

    @staticmethod
    def _extract_sql(output: str) -> str:
        """Extract one SQL statement from model output; reject explanation-only output."""
        text = str(output or "").strip()
        # Accept a single fenced SQL block, but never pass the fence to validator.
        fenced = re.fullmatch(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
        # Remove a common leading SQL: label, not arbitrary natural-language prose.
        text = re.sub(r"^SQL\s*:\s*", "", text, flags=re.IGNORECASE)
        return text.strip()

    @staticmethod
    def build_repair_prompt(question: str, schema: str, invalid_sql: str,
                            errors: Sequence[str]) -> str:
        error_text = "\n".join(f"- {error}" for error in errors) or "- Validation failed."
        return (
            "You are correcting a generated SQLite query in a Text-to-SQL system.\n"
            "Return exactly one read-only SQLite SELECT or WITH query.\n"
            "Return SQL only: no explanation, Markdown, or code fences.\n"
            "Preserve the user's intended meaning. Use only tables and columns in the schema.\n"
            "Do not invent schema elements. Do not use INSERT, UPDATE, DELETE, DDL, PRAGMA, "
            "ATTACH, or multiple statements.\n\n"
            f"Original question:\n{question.strip()}\n\n"
            f"Database schema:\n{schema.strip()}\n\n"
            f"SQL that failed validation:\n{invalid_sql.strip()}\n\n"
            f"Validation errors:\n{error_text}\n\n"
            "Corrected SQL:"
        )

    def repair(self, question: str, schema: str, invalid_sql: str,
               validation: Union[SQLValidationResult, Mapping[str, Any], Sequence[str], str, None],
               database_path: Union[str, Path]) -> SQLRepairResult:
        """Make at most one model call and validate its candidate against SQLite."""
        if not str(question or "").strip():
            raise ValueError("question must be a non-empty string")
        if not str(schema or "").strip():
            raise ValueError("schema must be a non-empty string")
        if not str(invalid_sql or "").strip():
            raise ValueError("invalid_sql must be a non-empty string")

        errors = self._errors(validation)
        prompt = self.build_repair_prompt(question, schema, invalid_sql, errors)
        metadata: Optional[Dict[str, Any]] = None
        # Prefer metadata when supported, but retain compatibility with the
        # minimal generate(prompt) interface and simple test doubles.
        generate_with_metadata = getattr(self.model, "generate_with_metadata", None)
        if callable(generate_with_metadata):
            generated = generate_with_metadata(prompt)
            if isinstance(generated, Mapping):
                metadata = dict(generated)
                raw_candidate = generated.get("text", "")
            else:
                raw_candidate = generated
        else:
            raw_candidate = self.model.generate(prompt)

        candidate = self._extract_sql(str(raw_candidate or ""))
        if not candidate:
            return SQLRepairResult(
                success=False, repaired_sql=None, attempts=1,
                initial_errors=errors,
                final_errors=["The model returned an empty SQL candidate."],
                validation=None, model_metadata=metadata,
            )

        checked = self.validator.validate(candidate, database_path)
        return SQLRepairResult(
            success=checked.is_valid,
            repaired_sql=candidate,
            attempts=1,
            initial_errors=errors,
            final_errors=list(checked.errors),
            validation=checked.to_dict(),
            model_metadata=metadata,
        )
