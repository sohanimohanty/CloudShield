"""Execute notebooks 01, 02, 16 end-to-end (no Jupyter required) to
prove they actually run with the current codebase.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
TARGETS = [
    "01_overall_performance.ipynb",
    "02_injection_rate_analysis.ipynb",
    "16_final_report_generator.ipynb",
]


def run_cells(nb_path: Path) -> dict:
    """Execute all code cells of a notebook in-process. Returns summary."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}
    n_cells = 0
    n_errors = 0
    errors = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        n_cells += 1
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        try:
            exec(compile(src, f"<{nb_path.name}:cell{i}>", "exec"), ns)
        except Exception as exc:
            n_errors += 1
            errors.append({"cell": i, "error": f"{type(exc).__name__}: {exc}"})
    return {"path": str(nb_path.name), "n_code_cells": n_cells,
            "n_errors": n_errors, "errors": errors}


if __name__ == "__main__":
    print("Smoke-testing target notebooks...")
    print()
    summaries = []
    for name in TARGETS:
        print(f"=== {name} ===")
        s = run_cells(NB_DIR / name)
        summaries.append(s)
        print(f"  code cells: {s['n_code_cells']}, errors: {s['n_errors']}")
        for e in s["errors"]:
            print(f"  cell {e['cell']}: {e['error']}")
        print()
    print("Summary:")
    for s in summaries:
        status = "OK" if s["n_errors"] == 0 else "FAIL"
        print(f"  [{status}] {s['path']}  ({s['n_code_cells']} cells)")
