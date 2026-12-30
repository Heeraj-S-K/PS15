"""One-command offline ML pipeline runner (generate -> train -> evaluate -> smoke test).

Usage (from repo root or ml/):
    ml/.venv/bin/python ml/run_all.py
    ml/.venv/bin/python ml/run_all.py --rows 10000
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent


def run_step(args: list[str]) -> None:
    cmd = [sys.executable, str(ML_DIR / args[0]), *args[1:]]
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ML_DIR), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full offline ML smoke-test pipeline.")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    run_step(["generate_synthetic_data.py", "--rows", str(args.rows), "--seed", str(args.seed)])
    train_args = ["train.py", "--seed", str(args.seed)]
    if args.no_gpu:
        train_args.append("--no-gpu")
    run_step(train_args)
    run_step(["evaluate.py"])
    run_step(["predict_smoke_test.py"])
    print("\nFull pipeline completed successfully. All artifacts are synthetic smoke-test outputs only.")


if __name__ == "__main__":
    main()
