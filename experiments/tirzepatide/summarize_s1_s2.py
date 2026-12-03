#!/usr/bin/env python3
"""Changes of each refitted learner from run A to S1 and S2, per partition, and the contrasts within each run.

python summarize_s1_s2.py results_main      (prints to stdout)"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = list(range(40, 70))
KINDS = ("gbm", "lin")
CONTRASTS = {"S1": [("V3", "V2"), ("V3", "V1"), ("V2", "V1")],
             "S2": [("V3", "V2"), ("V4", "V2"), ("V3", "V4")]}


def load(d):
    out = {}
    for p in d.glob("fair_*.json"):
        j = json.loads(p.read_text())
        out[j["seed"]] = j["learners"]
    assert sorted(out) == SEEDS, (str(d), len(out))
    return out


def v(runs, key, kind):
    return np.array([runs[s][key][kind]["V"] for s in SEEDS])


def main(root):
    base = HERE / root
    A = load(base / "A")
    for run in ("S1", "S2"):
        S = load(base / run)
        keys = list(S[SEEDS[0]])
        print(f"== {root} {run}: refitted {keys}")
        for k in keys:
            parts = []
            for kind in KINDS:
                d = v(S, k, kind) - v(A, k, kind)
                parts.append(f"{kind} median {np.median(d):+.3f} mean {d.mean():+.3f}")
            print(f"  change {run}-A  {k:4s}: " + " | ".join(parts))
        for kind in KINDS:
            print(f"  mean V {kind}: " + ", ".join(f"{k} {v(S, k, kind).mean():.3f} (A {v(A, k, kind).mean():.3f})"
                                                  for k in keys))
        for a, b in CONTRASTS[run]:
            parts = []
            for kind in KINDS:
                d = v(S, a, kind) - v(S, b, kind)
                q1, q3 = np.percentile(d, [25, 75])
                parts.append(f"{kind} {np.median(d):+.3f} [{q1:+.3f}, {q3:+.3f}] mean {d.mean():+.3f} "
                             f"n+ {(d > 0).sum()}")
            print(f"  {a}-{b}: " + " | ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_main")
