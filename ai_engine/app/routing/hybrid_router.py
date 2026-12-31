from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence

from .complexity_classifier import (
    ComplexityClassificationResult,
    QueryComplexityClassifier,
)


@dataclass
class HybridRoutingResult:
    """Structured result of routing a Text-to-SQL request across local/cloud engines."""

    question: str
    db_id: str
    selected_target: str  # "local" | "cloud"
    actual_target: str  # "local" | "cloud"
    fallback_used: bool
    fallback_reason: Optional[str]
    sql: str
    classification: Dict[str, Any]
    inference_seconds: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_sql_and_meta(output: Any) -> tuple[str, Dict[str, Any]]:
    """Accept either a plain SQL string or a dict from local/cloud callbacks."""
    if isinstance(output, str):
        return output.strip(), {}
    if isinstance(output, dict):
        sql = str(
            output.get("predicted_sql")
            or output.get("sql")
            or output.get("repaired_sql")
            or output.get("pre_repair_sql")
            or ""
        ).strip()
        meta = dict(output.get("metadata") or {})
        for key in ("pre_repair_sql", "repaired_sql", "repair_attempted", "repair_success"):
            if key in output:
                meta[key] = output[key]
        return sql, meta
    raise TypeError(f"Inference callback must return str or dict, got {type(output).__name__}")


class HybridQueryRouter:
    """
    Routes queries between a lightweight local model and a more capable cloud model
    based on QueryComplexityClassifier, with optional fallback from local to cloud.
    """

    def __init__(
        self,
        local_fn: Callable[[str, str], Any],
        cloud_fn: Optional[Callable[[str, str], Any]] = None,
        classifier: Optional[QueryComplexityClassifier] = None,
        enable_cloud_fallback: bool = True,
        cloud_available: bool = True,
    ) -> None:
        self.local_fn = local_fn
        self.cloud_fn = cloud_fn
        self.classifier = classifier or QueryComplexityClassifier()
        self.enable_cloud_fallback = enable_cloud_fallback
        self.cloud_available = cloud_available

    def route(
        self,
        question: str,
        db_id: str,
        *,
        linked_tables: Optional[Sequence[str]] = None,
        force_target: Optional[str] = None,
    ) -> HybridRoutingResult:
        classification: ComplexityClassificationResult = self.classifier.classify(
            question, linked_tables=linked_tables
        )

        if force_target in {"local", "cloud"}:
            selected = force_target
        else:
            selected = classification.recommended_target

        # If cloud is requested but unavailable or unconfigured, fall back to local
        fallback_used = False
        fallback_reason: Optional[str] = None
        actual = selected

        if selected == "cloud" and (self.cloud_fn is None or not self.cloud_available):
            actual = "local"
            fallback_used = True
            fallback_reason = "cloud_unavailable"

        start = time.perf_counter()
        try:
            if actual == "cloud":
                raw_out = self.cloud_fn(question, db_id)  # type: ignore[misc]
            else:
                raw_out = self.local_fn(question, db_id)

            sql, meta = _extract_sql_and_meta(raw_out)
            elapsed = time.perf_counter() - start

            # Optional local -> cloud fallback when local returns empty SQL
            if (
                actual == "local"
                and not sql
                and self.enable_cloud_fallback
                and self.cloud_fn is not None
                and self.cloud_available
            ):
                fallback_used = True
                fallback_reason = "empty_local_output"
                actual = "cloud"
                fb_start = time.perf_counter()
                raw_out = self.cloud_fn(question, db_id)
                sql, meta = _extract_sql_and_meta(raw_out)
                elapsed += time.perf_counter() - fb_start

            return HybridRoutingResult(
                question=question,
                db_id=db_id,
                selected_target=selected,
                actual_target=actual,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                sql=sql,
                classification=classification.to_dict(),
                inference_seconds=elapsed,
                error=None,
                metadata=meta,
            )

        except Exception as exc:
            # Optional local -> cloud fallback on exception
            if (
                actual == "local"
                and self.enable_cloud_fallback
                and self.cloud_fn is not None
                and self.cloud_available
            ):
                try:
                    fb_start = time.perf_counter()
                    raw_out = self.cloud_fn(question, db_id)
                    sql, meta = _extract_sql_and_meta(raw_out)
                    elapsed = time.perf_counter() - start
                    return HybridRoutingResult(
                        question=question,
                        db_id=db_id,
                        selected_target=selected,
                        actual_target="cloud",
                        fallback_used=True,
                        fallback_reason=f"local_error:{type(exc).__name__}",
                        sql=sql,
                        classification=classification.to_dict(),
                        inference_seconds=elapsed,
                        error=None,
                        metadata=meta,
                    )
                except Exception as fb_exc:
                    elapsed = time.perf_counter() - start
                    return HybridRoutingResult(
                        question=question,
                        db_id=db_id,
                        selected_target=selected,
                        actual_target="cloud",
                        fallback_used=True,
                        fallback_reason=f"local_error:{type(exc).__name__}",
                        sql="",
                        classification=classification.to_dict(),
                        inference_seconds=elapsed,
                        error=f"{type(fb_exc).__name__}: {fb_exc}",
                        metadata={},
                    )

            elapsed = time.perf_counter() - start
            return HybridRoutingResult(
                question=question,
                db_id=db_id,
                selected_target=selected,
                actual_target=actual,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                sql="",
                classification=classification.to_dict(),
                inference_seconds=elapsed,
                error=f"{type(exc).__name__}: {exc}",
                metadata={},
            )