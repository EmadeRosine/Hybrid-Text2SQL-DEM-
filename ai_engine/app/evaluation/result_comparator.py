from collections import Counter
import re

def _freeze(value):
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    return value

def execution_results_match(predicted_rows, gold_rows, predicted_sql="", gold_sql=""):
    p = [_freeze(tuple(row)) for row in (predicted_rows or [])]
    g = [_freeze(tuple(row)) for row in (gold_rows or [])]
    ordered = bool(re.search(r"\border\s+by\b", predicted_sql or "", re.I)
                   or re.search(r"\border\s+by\b", gold_sql or "", re.I))
    return p == g if ordered else Counter(p) == Counter(g)
