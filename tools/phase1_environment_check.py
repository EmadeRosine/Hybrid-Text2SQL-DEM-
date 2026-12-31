"""Non-destructive Phase 1 environment and repository diagnostic.
Run from the project root: python tools/phase1_environment_check.py
This script does not install packages, download models, or modify project data.
"""
from __future__ import annotations
import ast
import importlib.util
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIDER = ROOT / "data" / "spider"
EXPECTED_DATA = [
    SPIDER / "simple_dev.json",
    SPIDER / "complex_dev.json",
    SPIDER / "dev.json",
    SPIDER / "train_spider.json",
    SPIDER / "train_others.json",
    SPIDER / "tables.json",
    SPIDER / "database",
]
MODULES = ["torch", "transformers", "accelerate", "sentencepiece", "safetensors", "psutil"]
SOURCE_FILES = [ROOT / "embedding_text2sql_experiments.py", ROOT / "experiment_results.py"]

def main() -> int:
    report = {
        "project_root": str(ROOT),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "architecture": platform.architecture()[0],
        "module_importability": {},
        "source_syntax": {},
        "spider_assets": {},
        "torch": {},
        "model_cache": {},
    }
    for module in MODULES:
        try:
            report["module_importability"][module] = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            report["module_importability"][module] = False
    for path in SOURCE_FILES:
        if path.exists():
            try:
                ast.parse(path.read_text(encoding="utf-8"))
                report["source_syntax"][path.name] = "PASS"
            except Exception as exc:
                report["source_syntax"][path.name] = f"FAIL: {type(exc).__name__}: {exc}"
        else:
            report["source_syntax"][path.name] = "MISSING"
    for path in EXPECTED_DATA:
        report["spider_assets"][str(path.relative_to(ROOT))] = path.exists()
    try:
        import torch
        report["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "cpu_threads": torch.get_num_threads(),
        }
    except Exception as exc:
        report["torch"] = {"import_error": f"{type(exc).__name__}: {exc}"}
    try:
        from transformers import __version__ as transformers_version
        report["transformers_version"] = transformers_version
    except Exception as exc:
        report["transformers_version"] = f"IMPORT ERROR: {type(exc).__name__}: {exc}"
    hf_home = Path.home() / ".cache" / "huggingface" / "hub"
    report["model_cache"] = {"huggingface_hub_cache": str(hf_home), "cache_exists": hf_home.exists()}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = ROOT / "phase1_environment_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport saved to: {out}")
    print("NOTE: importability checks do not prove model inference works. Run the separate model smoke test after reviewing this report.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
