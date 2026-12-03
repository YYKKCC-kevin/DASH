#!/usr/bin/env python3
"""Summary of S3 next to run A on the same 30 partitions.

python summarize_s3.py      -> results_s3/r30_summary_S3b.txt"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize_main import KINDS, SETTINGS, load_dir, stat, v  # noqa: E402

NAMES = ("V1", "V2", "V3", "V4", "DWL")
PAIRS = (("V2", "V1"), ("V3", "V2"), ("V3", "V1"), ("V3", "V4"), ("V3", "DWL"), ("V1", "DWL"))


def msd(x):
    return f"{x.mean():.3f} ({x.std(ddof=1):.3f})"


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "S3b"
    S3, A = load_dir(HERE / "results_s3" / run), load_dir(HERE / "results_main" / "A")
    seeds = sorted(S3)
    assert seeds == list(range(40, 70)) and sorted(A) == seeds, (len(S3), len(A))
    c0 = S3[seeds[0]]
    L = ["Run S3 next to run A; 30 splits; mean (split SD); per split S3 - A as median [Q1, Q3], mean, n+/30", "",
         f"S3 cohort counts (seed {seeds[0]}): {c0.get('cohort_counts')}", ""]
    for setting in SETTINGS:
        L.append(f"-- values, {setting} --")
        for m in NAMES:
            row = f"  {m:4s}"
            for k in KINDS:
                a = np.array([v(S3[s]["learners"][m], setting, k) for s in seeds])
                b = np.array([v(A[s]["learners"][m], setting, k) for s in seeds])
                row += f" | {k}: S3 {msd(a)} A {msd(b)} S3-A {stat(a - b)}"
            L.append(row)
    for setting in SETTINGS:
        L.append(f"-- contrasts, {setting} --")
        for x, y in PAIRS:
            for k in KINDS:
                d3 = np.array([v(S3[s]["learners"][x], setting, k) - v(S3[s]["learners"][y], setting, k) for s in seeds])
                dA = np.array([v(A[s]["learners"][x], setting, k) - v(A[s]["learners"][y], setting, k) for s in seeds])
                L.append(f"  {x}-{y:4s} {k}: S3 {stat(d3)} | A {stat(dA)}")
    L.append("-- c = .10 support restriction, mean over splits: mass moved (test), fallback share (test) --")
    for m in NAMES:
        r3 = [S3[s]["learners"][m]["restricted"]["0.10"] for s in seeds]
        rA = [A[s]["learners"][m]["restricted"]["0.10"] for s in seeds]
        L.append(f"  {m:4s} S3 {np.mean([r['mass_moved_test'] for r in r3]):.3f} "
                 f"{np.mean([r['fallback_share_test'] for r in r3]):.3f} | A "
                 f"{np.mean([r['mass_moved_test'] for r in rA]):.3f} {np.mean([r['fallback_share_test'] for r in rA]):.3f}")
    L.append("-- selections equal to run A (per learner, of 30) --")
    for m in NAMES:
        L.append(f"  {m:4s} {sum(S3[s]['learners'][m]['selected'] == A[s]['learners'][m]['selected'] for s in seeds)}")
    text = "\n".join(L)
    (HERE / "results_s3" / f"r30_summary_{run}.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
