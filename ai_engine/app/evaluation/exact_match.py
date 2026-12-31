import re

def normalize_sql(sql):
    if not sql:
        return ""
    value = re.sub(r"\s+", " ", sql.strip().rstrip(";").lower())
    return re.sub(r"\s*([(),.])\s*", r"\1", value)

class ExactMatchEvaluator:
    """Use official Spider matcher callback when supplied."""
    def __init__(self, spider_matcher=None):
        self.spider_matcher = spider_matcher

    @property
    def protocol(self):
        return "spider_structural" if self.spider_matcher else "normalized_sql_string"

    def compare(self, predicted_sql, gold_sql, example=None):
        if self.spider_matcher:
            return bool(self.spider_matcher(predicted_sql, gold_sql, example))
        return normalize_sql(predicted_sql) == normalize_sql(gold_sql)
