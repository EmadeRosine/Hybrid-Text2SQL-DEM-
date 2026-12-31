"""Few-shot demonstration retrieval migrated from the recovered research code.

The retriever only accepts caller-supplied training examples. Evaluation/dev
examples must never be added to this pool. Embeddings are injected so importing
this module does not load a transformer model or require a GPU.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "give", "how", "in", "is", "list", "of", "on", "show", "that", "the",
    "to", "what", "where", "which", "who", "with",
}


def tokenize(text: Any) -> List[str]:
    """Match the tokenization rule used by the original experiment runner."""
    return [
        token for token in re.findall(
            r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?", str(text).lower()
        ) if token not in STOPWORDS
    ]


def clean_sql(sql: Any) -> str:
    text = str(sql or "").replace("```sql", "").replace("```", "").strip()
    if "SQL:" in text:
        text = text.split("SQL:")[-1].strip()
    match = re.search(r"(?is)\b(select|with)\b.+", text)
    if match:
        text = match.group(0)
    return re.sub(r"\s+", " ", text.split(";")[0].strip())


def normalize_sql(sql: Any) -> str:
    text = clean_sql(sql).lower()
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s*=\s*", " = ", text)
    return re.sub(r"\s+", " ", text).strip().rstrip(";")


def question_family(question: str) -> str:
    q = f" {question.lower()} "
    labels = []
    if any(term in q for term in [" average ", " minimum ", " maximum ", " total ", " count ", " how many "]):
        labels.append("aggregation")
    if any(term in q for term in [" each ", " per ", " grouped ", " for every "]):
        labels.append("grouping")
    if any(term in q for term in [" oldest ", " youngest ", " highest ", " lowest ", " top ", " first ", " last "]):
        labels.append("ordering")
    if any(term in q for term in [" different ", " distinct ", " unique "]):
        labels.append("distinct")
    if any(term in q for term in [" between ", " above ", " below ", " more than ", " less than ", " where "]):
        labels.append("filter")
    if any(term in q for term in [" both ", " together ", " corresponding ", " related "]):
        labels.append("possible_join")
    return "+".join(labels) if labels else "simple_select"


def sql_family(sql: str) -> str:
    text = f" {normalize_sql(sql)} "
    labels = []
    if " join " in text: labels.append("join")
    if text.count(" select ") > 1: labels.append("nested")
    if " group by " in text or " having " in text: labels.append("grouping")
    if any(fn in text for fn in ["count(", "avg(", "min(", "max(", "sum("]): labels.append("aggregation")
    if " order by " in text: labels.append("ordering")
    if " distinct " in text: labels.append("distinct")
    if " where " in text: labels.append("filter")
    if any(term in text for term in [" union ", " intersect ", " except "]): labels.append("set_operation")
    return "+".join(labels) if labels else "simple_select"


def sql_operator_set(sql: str) -> List[str]:
    text = f" {normalize_sql(sql)} "
    checks = [
        ("join", " join " in text), ("nested", text.count(" select ") > 1),
        ("group_by", " group by " in text), ("having", " having " in text),
        ("order_by", " order by " in text), ("distinct", " distinct " in text),
        ("where", " where " in text), ("limit", " limit " in text),
        ("aggregation", any(fn in text for fn in ["count(", "avg(", "min(", "max(", "sum("])),
        ("set_operation", any(term in text for term in [" union ", " intersect ", " except "])),
    ]
    found = [name for name, present in checks if present]
    return found or ["simple_select"]


def question_operator_set(question: str) -> List[str]:
    family = set(question_family(question).split("+"))
    mapping = [("aggregation", "aggregation"), ("grouping", "group_by"),
               ("ordering", "order_by"), ("distinct", "distinct"),
               ("filter", "where"), ("possible_join", "join")]
    found = [operator for label, operator in mapping if label in family]
    return found or ["simple_select"]


def overlap_score(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = {str(item).lower() for item in left if str(item)}
    right_set = {str(item).lower() for item in right if str(item)}
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def _to_vector(value: Any) -> List[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    if value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return [float(x) for x in value]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    return sum(a * b for a, b in zip(left, right))


class DemonstrationRetriever:
    """Retrieve diverse Spider-training demonstrations using lexical or vector similarity.

    Args:
        training_examples: Spider training rows (question/query/db_id fields).
        embedder: Object exposing encode(list[str]); required only for embedding mode.
        catalog: Optional object exposing load(db_id), used for schema-aware example terms.
        schema_reference_extractor: Optional callable(query, schema) -> {tables, columns}.
        max_examples: Maximum training examples indexed in memory.
    """
    def __init__(
        self,
        training_examples: Sequence[Dict[str, Any]],
        embedder: Any = None,
        catalog: Any = None,
        max_examples: int = 3000,
        schema_reference_extractor: Optional[Callable[[str, Dict[str, Any]], Dict[str, List[str]]]] = None,
    ):
        self.embedder = embedder
        self.catalog = catalog
        self.examples: List[Dict[str, Any]] = []
        for sample in list(training_examples)[:max_examples]:
            question, query = sample.get("question", ""), sample.get("query", "")
            schema_terms: List[str] = []
            if catalog is not None and schema_reference_extractor and sample.get("db_id"):
                try:
                    refs = schema_reference_extractor(query, catalog.load(sample["db_id"]))
                    schema_terms = list(refs.get("tables", [])) + list(refs.get("columns", []))
                except Exception:
                    schema_terms = []
            self.examples.append({
                "question": question, "query": query,
                "db_id": sample.get("db_id", ""),
                "source": sample.get("source", "spider_training"),
                "question_tokens": set(tokenize(question)),
                "family": sql_family(query), "operators": sql_operator_set(query),
                "schema_terms": schema_terms,
            })
        self.example_vectors = None
        if embedder is not None and self.examples:
            encoded = embedder.encode([item["question"] for item in self.examples])
            if hasattr(encoded, "detach"):
                encoded = encoded.detach().cpu().tolist()
            self.example_vectors = [_to_vector(row) for row in encoded]

    def rerank(self, scored: Sequence[Tuple[float, Dict[str, Any]]], question: str,
               target_schema_terms: Sequence[str]) -> List[Tuple[float, Dict[str, Any]]]:
        question_ops = set(question_operator_set(question))
        predicted_family = set(question_family(question).split("+"))
        join_requested = "join" in question_ops or "possible_join" in predicted_family
        reranked = []
        for base_score, example in scored:
            example_ops = set(example.get("operators", []))
            example_family = set(str(example.get("family", "")).split("+"))
            operator_match = overlap_score(question_ops, example_ops)
            family_match = overlap_score(predicted_family, example_family)
            schema_overlap = overlap_score(target_schema_terms, example.get("schema_terms", []))
            join_penalty = 0.25 if not join_requested and "join" in example_ops else 0.0
            complexity_penalty = 0.05 * max(0, len(example_ops) - len(question_ops))
            final_score = (float(base_score) + 0.35 * operator_match +
                           0.20 * family_match + 0.15 * schema_overlap -
                           join_penalty - complexity_penalty)
            enriched = dict(example)
            enriched.update({
                "retrieval_base_score": round(float(base_score), 6),
                "retrieval_rerank_score": round(final_score, 6),
                "operator_match": round(operator_match, 4),
                "family_match": round(family_match, 4),
                "schema_overlap": round(schema_overlap, 4),
                "join_penalty": round(join_penalty, 4),
            })
            reranked.append((final_score, enriched))
        return sorted(reranked, key=lambda item: item[0], reverse=True)

    @staticmethod
    def _is_same_question(example: Dict[str, Any], question: str, db_id: str) -> bool:
        return (example["db_id"] == db_id and
                example["question"].strip().lower() == question.strip().lower())

    def lexical(self, question: str, db_id: str = "", k: int = 4,
                target_schema_terms: Sequence[str] = ()) -> List[Dict[str, Any]]:
        if k <= 0 or not self.examples:
            return []
        question_tokens = set(tokenize(question))
        predicted_family = set(question_family(question).split("+"))
        scored = []
        for example in self.examples:
            if self._is_same_question(example, question, db_id):
                continue
            union = len(question_tokens | example["question_tokens"]) or 1
            lexical_score = len(question_tokens & example["question_tokens"]) / union
            example_family = set(example["family"].split("+"))
            family_score = len(predicted_family & example_family) / max(1, len(predicted_family))
            scored.append((0.8 * lexical_score + 0.2 * family_score, example))
        return self._diverse_top_k(self.rerank(scored, question, target_schema_terms), k)

    def embedding(self, question: str, db_id: str = "", k: int = 4,
                  target_schema_terms: Sequence[str] = ()) -> List[Dict[str, Any]]:
        if self.embedder is None or self.example_vectors is None:
            raise RuntimeError("Embedding retrieval requires an embedder and a non-empty training pool")
        if k <= 0 or not self.examples:
            return []
        vector = _to_vector(self.embedder.encode([question]))
        scores = [_dot(item, vector) for item in self.example_vectors]
        candidate_count = min(len(self.examples), max(20, k * 8))
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:candidate_count]
        scored = []
        for index in indices:
            example = self.examples[index]
            if self._is_same_question(example, question, db_id):
                continue
            scored.append((scores[index], example))
        return self._diverse_top_k(self.rerank(scored, question, target_schema_terms), k)

    @staticmethod
    def _diverse_top_k(scored_examples: Sequence[Tuple[float, Dict[str, Any]]], k: int) -> List[Dict[str, Any]]:
        selected: List[Dict[str, Any]] = []
        family_counts = Counter()
        for _, example in sorted(scored_examples, key=lambda item: item[0], reverse=True):
            family = example["family"]
            if family_counts[family] >= 2 and len(selected) < k - 1:
                continue
            selected.append(example)
            family_counts[family] += 1
            if len(selected) >= k:
                break
        return selected
