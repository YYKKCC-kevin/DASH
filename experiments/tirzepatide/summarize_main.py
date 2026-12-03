#!/usr/bin/env python3
"""Summaries of run A, S1, S2 and the comparators.

python summarize_main.py
  -> results_main/r26_{A,S1,S2}_summary.txt and _long.csv, results_main/r27/r27_summary.txt and r27_long.csv
Medians, interquartile ranges, means and the number of partitions out of 30 with a positive difference."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_ablation as s26  # noqa: E402
import summarize_comparators as s27  # noqa: E402

R29 = HERE / "results_main"
KINDS = ("gbm", "lin")
SETTINGS = ("unrestricted", "0.05", "0.10")


def load_dir(d):
    return {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in sorted(Path(d).glob("fair_*.json"))}


def v(entry, setting, kind):
    return entry[kind]["V"] if setting == "unrestricted" else entry["restricted"][setting][kind]["V"]


def stat(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return f"{med:+.3f} [{q1:+.3f}, {q3:+.3f}] mean {x.mean():+.3f}, {(x > 0).sum()}/{len(x)}"


def main():
    s26.OUT = R29
    for run in ("A", "S1", "S2"):
        if len(list((R29 / run).glob("fair_*.json"))) == 30:
            sys.argv = ["summarize_ablation.py", "--run", run]
            s26.main()
    have27 = len(list((R29 / "r27").glob("fair_*.json"))) == 30
    if have27:
        s27.OUT = R29 / "r27"

        def load():
            A, R = load_dir(R29 / "A"), load_dir(R29 / "r27")
            seeds = sorted(R)
            assert seeds == sorted(A) == list(range(40, 70)), (len(seeds), len(A))
            for s in seeds:
                assert R[s]["table_hash"] == A[s]["table_hash"], s
            return seeds, A, R
        s27.load = load
        s27.main()


if __name__ == "__main__":
    main()
