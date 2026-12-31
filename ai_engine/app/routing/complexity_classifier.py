from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ComplexityClassificationResult:
    """Structured output of the rule-based query complexity classifier."""

    question: str
    complexity_score: int
    complexity_level: str  # "simple" | "medium" | "complex"
    recommended_target: str  # "local" | "cloud"
    signals: List[str] = field(default_factory=list)
    linked_table_count: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QueryComplexityClassifier:
    """
    Lightweight, deterministic complexity classifier for hybrid edge-cloud routing.
    Designed to run in sub-millisecond time on low-resource CPU hardware without
    loading an extra ML model.
    """

    def __init__(
        self,
        medium_threshold: int = 2,
        complex_threshold: int = 4,
        route_medium_to_cloud: bool = False,
    ) -> None:
        if medium_threshold < 1 or complex_threshold <= medium_threshold:
            raise ValueError(
                "Thresholds must satisfy 1 <= medium_threshold < complex_threshold."
            )
        self.medium_threshold = medium_threshold
        self.complex_threshold = complex_threshold
        self.route_medium_to_cloud = route_medium_to_cloud

        self._patterns: List[tuple[str, int, re.Pattern[str]]] = [
            (
                "aggregation",
                1,
                re.compile(
                    r"\b(count|how many|total|sum|average|avg|maximum|max|minimum|min|highest|lowest|oldest|youngest)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "grouping",
                2,
                re.compile(
                    r"\b(for each|group by|grouped by|per\s+\w+|each\s+\w+|by\s+category|having)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "ordering_limit",
                1,
                re.compile(
                    r"\b(order by|sort|sorted|top\s+\d+|bottom\s+\d+|most|least|first\s+\d+|last\s+\d+)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "comparison_filter",
                1,
                re.compile(
                    r"\b(greater than|less than|more than|fewer than|at least|at most|between|above|below|after|before|older than|younger than)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "negation_exclusion",
                2,
                re.compile(
                    r"\b(not|no\s+\w+|never|without|except|exclude|excluding|none|neither|do not have|don't have|does not have|doesn't have)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "set_operation",
                3,
                re.compile(
                    r"\b(both\s+.+\s+and|either\s+.+\s+or|union|intersect|but not)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "nested_or_superlative",
                2,
                re.compile(
                    r"\b(second highest|third highest|more than average|above average|below average|same\s+\w+\s+as|whose|that have more than|who have more than)\b",
                    re.IGNORECASE,
                ),
            ),
            (
                "distinct",
                1,
                re.compile(r"\b(distinct|unique|different)\b", re.IGNORECASE),
            ),
        ]

    def classify(
        self,
        question: str,
        *,
        linked_tables: Optional[Sequence[str]] = None,
    ) -> ComplexityClassificationResult:
        text = (question or "").strip()
        if not text:
            return ComplexityClassificationResult(
                question="",
                complexity_score=0,
                complexity_level="simple",
                recommended_target="local",
                signals=[],
                linked_table_count=0 if linked_tables is not None else None,
            )

        score = 0
        signals: List[str] = []

        for name, weight, pattern in self._patterns:
            if pattern.search(text):
                score += weight
                signals.append(name)

        word_count = len(text.split())
        if word_count >= 18:
            score += 1
            signals.append("long_question")

        linked_count: Optional[int] = None
        if linked_tables is not None:
            unique_tables = {t.strip().lower() for t in linked_tables if t and t.strip()}
            linked_count = len(unique_tables)
            if linked_count == 2:
                score += 1
                signals.append("two_table_join")
            elif linked_count >= 3:
                score += 3
                signals.append("multi_table_join")

        if score >= self.complex_threshold:
            level = "complex"
            target = "cloud"
        elif score >= self.medium_threshold:
            level = "medium"
            target = "cloud" if self.route_medium_to_cloud else "local"
        else:
            level = "simple"
            target = "local"

        return ComplexityClassificationResult(
            question=text,
            complexity_score=score,
            complexity_level=level,
            recommended_target=target,
            signals=signals,
            linked_table_count=linked_count,
        )