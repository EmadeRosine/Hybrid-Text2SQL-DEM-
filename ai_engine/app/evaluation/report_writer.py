import csv
import json
from pathlib import Path

class EvaluationReportWriter:
    @staticmethod
    def write_json(report, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        return str(path)

    @staticmethod
    def write_csv(report, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        rows = report.get("records", [])
        if not rows:
            path.write_text("", encoding="utf-8"); return str(path)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(rows)
        return str(path)

    @staticmethod
    def write_all(report, output_dir, prefix="evaluation"):
        out = Path(output_dir)
        return {
            "json": EvaluationReportWriter.write_json(report, out / f"{prefix}_report.json"),
            "csv": EvaluationReportWriter.write_csv(report, out / f"{prefix}_predictions.csv"),
        }
