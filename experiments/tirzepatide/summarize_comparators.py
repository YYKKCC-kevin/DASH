#!/usr/bin/env python3
"""Summary of the eight learners and two references (comparators next to run A)."""
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_main" / "r27"
EIGHT = ["DASH-IDR", "DWL-IDR", "AUX-IDR", "Grid-SOWL", "Grid-SAL", "Broadcast-Q", "L-O", "K-O"]
REFS = ["DWL (unweighted)", "BC"]
SRC = {"DASH-IDR": ("A", "V3"), "DWL-IDR": ("A", "V1"), "DWL (unweighted)": ("A", "DWL"), "AUX-IDR": ("R27", "Aux"),
       "Grid-SOWL": ("R27", "Grid-SOWL"), "Grid-SAL": ("R27", "Grid-SAL"), "Broadcast-Q": ("R27", "Broadcast-Q"),
       "L-O": ("R27", "L-O"), "K-O": ("R27", "K-O"), "BC": ("R27", "BC")}
KINDS = ("gbm", "lin")
SETTINGS = ("unrestricted", "0.05", "0.10")
BUDGET = {"DASH-IDR": "224 candidates (14 phi x 8 lambda_dc_aux x 2 b), val FQE-gbm",
          "DWL-IDR": "224 candidates (14 phi x 8 lambda_win scale x 2 b), val FQE-gbm",
          "DWL (unweighted)": "28 candidates (14 phi x 2 b), val FQE-gbm",
          "AUX-IDR": "6 candidates (phi_n .6/1.2/2.4 x b 0/2), val FQE-gbm",
          "Grid-SOWL": "6 candidates (tau_R .5/1/2 x b), val FQE-gbm",
          "Grid-SAL": "6 candidates (kappa -1/0/1 x b, tau_R from Grid-SOWL), val FQE-gbm",
          "Broadcast-Q": "3 candidates (lambda_support 0/.1/1), val FQE-gbm",
          "L-O": "C by 5-fold V_eps CV on train, phi (8 values) by V_eps on val",
          "K-O": "C and bandwidth (5 x 3) by 5-fold V_eps CV on train, phi (8 values) by V_eps on val",
          "BC": "BC-logit (4 C) and BC-gbm (6 settings), val log-loss; lower log-loss reported"}


def load():
    A = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in (HERE / "results_main" / "A").glob("fair_*.json")}
    R = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in OUT.glob("fair_*.json")}
    seeds = sorted(R)
    assert seeds == sorted(A) == list(range(40, 70)), (len(seeds), len(A))
    for s in seeds:
        assert R[s]["table_hash"] == A[s]["table_hash"], s
    return seeds, A, R


def entry(A, R, s, m):
    src, key = SRC[m]
    return (A if src == "A" else R)[s]["learners"][key]


def values(seeds, A, R, setting, kind):
    t = {}
    for m in EIGHT + REFS:
        L = [entry(A, R, s, m) for s in seeds]
        t[m] = np.array([x[kind]["V"] if setting == "unrestricted" else x["restricted"][setting][kind]["V"] for x in L])
    return t


def describe(d):
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return dict(median=float(med), q1=float(q1), q3=float(q3), mean=float(d.mean()), npos=int((d > 0).sum()))


def main():
    seeds, A, R = load()
    n = len(seeds)
    lines = [f"Comparators and run A; 935 decisions; {n} splits; step tables equal in {n}/{n}", ""]
    ew = np.array([R[s]["effective_aux_weight"] for s in seeds])
    lines.append(f"AUX-IDR effective auxiliary weight (training split): median {np.median(ew):.3f} "
                 f"[{ew.min():.3f}, {ew.max():.3f}]")
    lines.append("")
    long = []
    for setting in SETTINGS:
        V = {k: values(seeds, A, R, setting, k) for k in KINDS}
        head = "unrestricted (primary)" if setting == "unrestricted" else \
            f"dose-support restriction c = {setting} (secondary; modified policies; selection unchanged)"
        lines.append(f"=== {head} ===")
        rank = {k: np.mean([rankdata([-V[k][m][i] for m in EIGHT]) for i in range(n)], axis=0) for k in KINDS}
        lines.append(f"{'':20s}" + "".join(f"{'FQE-' + k + ' V (SE)':>20s}{'rank':>7s}" for k in KINDS))
        for m in EIGHT + REFS:
            row = f"{m:20s}"
            for k in KINDS:
                x = V[k][m]
                rk = f"{rank[k][EIGHT.index(m)]:7.2f}" if m in EIGHT else f"{'ref':>7s}"
                row += f"{x.mean():13.3f} ({x.std(ddof=1) / np.sqrt(n):.3f}){rk}"
            lines.append(row)
        lines.append("Paired DASH-IDR - X per split: median [Q1, Q3], mean, n+/30")
        for m in EIGHT[1:] + REFS:
            st = {k: describe(V[k]["DASH-IDR"] - V[k][m]) for k in KINDS}
            lines.append(f"  {m:20s} " + " | ".join(
                f"{k} {st[k]['median']:+.3f} [{st[k]['q1']:+.3f}, {st[k]['q3']:+.3f}], {st[k]['mean']:+.3f}, "
                f"{st[k]['npos']}/{n}" for k in KINDS))
            for k in KINDS:
                long.append(dict(setting=setting, a="DASH-IDR", b=m, kind=k, **st[k]))
        if setting != "unrestricted":
            lines.append("Mass moved / fallback share on test (mean over splits):")
            for m in EIGHT + REFS:
                L = [entry(A, R, s, m)["restricted"][setting] for s in seeds]
                lines.append(f"  {m:20s} mass moved {np.mean([x['mass_moved_test'] for x in L]):.3f}, "
                             f"fallback {np.mean([x['fallback_share_test'] for x in L]):.3f}")
        lines.append("")

    lines.append("Selected settings (comparators):")
    for m, key, f in (("AUX-IDR", "Aux", lambda x: (x["phi"], x["b"])), ("Grid-SOWL", "Grid-SOWL", lambda x: (x["tau"], x["b"])),
                      ("Grid-SAL", "Grid-SAL", lambda x: (x["kappa"], x["b"])), ("Broadcast-Q", "Broadcast-Q", lambda x: x["lsup"])):
        sel = [R[s]["learners"][key]["selected"] for s in seeds]
        idx = [R[s]["learners"][key]["selected_index"] for s in seeds]
        nc = R[seeds[0]]["learners"][key]["n_candidates"]
        lines.append(f"  {m}: {dict(sorted(Counter(map(f, sel)).items()))}; grid position {dict(sorted(Counter(idx).items()))} of {nc}")
    for m in ("L-O", "K-O"):
        sel = [R[s]["learners"][m]["selected"] for s in seeds]
        ph = Counter(x["phi"] for x in sel)
        lines.append(f"  {m}: phi {dict(sorted(ph.items()))} (edge .05/.4: {ph.get(.05, 0) + ph.get(.4, 0)}/{n}); "
                     f"C {dict(sorted(Counter(x['C'] for x in sel).items()))}"
                     + (f"; gamma_c {dict(sorted(Counter(x['gamma_c'] for x in sel).items()))}" if m == "K-O" else ""))
    bc = [R[s]["learners"]["BC"]["selected"]["learner"] for s in seeds]
    lines.append(f"  BC: {dict(Counter(bc))}")
    lines.append("")
    lines.append("Search space and selection criterion (no equal-tuning claim):")
    for m in EIGHT + REFS:
        lines.append(f"  {m:20s} {BUDGET[m]}")
    lines.append("")
    lines.append("Rare-dose share (mean over test steps of sum_a pi_K 1{p_hat < c}), mean over splits; mean code:")
    for m in EIGHT + REFS:
        L = [entry(A, R, s, m) for s in seeds]
        lines.append(f"  {m:20s} c.05 {np.mean([x['rare']['0.05'] for x in L]):.3f}  c.10 "
                     f"{np.mean([x['rare']['0.10'] for x in L]):.3f}  mean code {np.mean([x['mean_code_test'] for x in L]):.2f}")
    text = "\n".join(lines)
    (OUT / "r27_summary.txt").write_text(text + "\n")
    with open(OUT / "r27_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long[0]))
        w.writeheader()
        w.writerows(long)
    print(text)


if __name__ == "__main__":
    main()
