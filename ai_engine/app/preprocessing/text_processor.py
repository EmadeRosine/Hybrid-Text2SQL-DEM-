"""Text preprocessing helpers migrated from the recovered research implementation.

The initial migration intentionally preserves the tokenization behavior used by
embedding_text2sql_experiments.py so historical experiments remain comparable.
"""
from __future__ import annotations

import re
from typing import Any, List

STOPWORDS = {
    "a", "an", "and", "are", "all", "by", "do", "does", "for", "from",
    "give", "how", "in", "is", "list", "of", "on", "show", "that", "the",
    "to", "what", "where", "which", "who", "with",
}

_TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_question(text: Any) -> str:
    """Normalize whitespace while preserving words, punctuation and numbers."""
    return _WHITESPACE_PATTERN.sub(" ", str(text or "")).strip()


def tokenize(text: Any) -> List[str]:
    """Return lowercase word/identifier/number tokens, excluding legacy stopwords.

    This deliberately matches the original experiment script's tokenize() logic.
    Do not change stopword policy during the baseline migration.
    """
    return [
        token
        for token in _TOKEN_PATTERN.findall(str(text).lower())
        if token not in STOPWORDS
    ]


def preprocess_question(text: Any) -> dict:
    """Return normalized text and tokens for downstream schema linking."""
    normalized = normalize_question(text)
    return {"original": str(text or ""), "normalized": normalized, "tokens": tokenize(normalized)}
