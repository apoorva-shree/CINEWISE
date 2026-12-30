"""Explicit, controlled offline model retraining workflow for CINEWISE.

Does NOT run automatically on individual user ratings — instead, online feedback
updates user preference profiles immediately, and this script performs full
scheduled/manual retraining of the ML artifacts.

Usage:
    .venv\\Scripts\\python.exe scripts/retrain.py
    .venv\\Scripts\\python.exe scripts/retrain.py --skip-preprocess
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, script: str) -> None:
    print(f"\n=== {label}: {script} ===")
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"Step failed: {script} (exit code {res.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CINEWISE offline retraining pipeline.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Reuse existing data/processed/ artifacts.")
    args = parser.parse_args()

    if not args.skip_preprocess:
        run_step("1/3 Rebuild dataset & splits", "build_dataset.py")
    run_step("2/3 Train base recommenders", "train_models.py")
    run_step("3/3 Tune hybrid & run held-out test eval", "evaluate_hybrid.py")
    print("\nRetraining pipeline completed successfully.")


if __name__ == "__main__":
    main()
