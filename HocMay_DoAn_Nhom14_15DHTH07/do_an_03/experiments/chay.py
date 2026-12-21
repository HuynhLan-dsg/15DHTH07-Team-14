"""
DA03 - Chay tat ca thuc nghiem

Su dung:
python experiments/chay.py --tat-ca
"""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


EXPERIMENTS = [
    "experiments.pca_experiment",
    "experiments.decision_tree_experiment",
    "experiments.cross_validation",
    "experiments.compare_model",
    "experiments.baseline_experiment",
    "experiments.extract_rules",
    "experiments.export_results",
]


def run_experiment(module):

    print(f"\n{'=' * 60}", flush=True)
    print(f"DANG CHAY: {module}", flush=True)
    print(f"{'=' * 60}", flush=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            module
        ],
        cwd=ROOT,
        check=True
    )

    print(
        f"HOAN THANH: {module}",
        flush=True
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tat-ca",
        action="store_true",
        help="Chay tat ca thuc nghiem"
    )

    args = parser.parse_args()

    if not args.tat_ca:
        parser.print_help()
        return

    for module in EXPERIMENTS:
        run_experiment(module)

    print("\nDA CHAY XONG TOAN BO THUC NGHIEM!")


if __name__ == "__main__":
    main()