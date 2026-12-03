#!/usr/bin/env python3
"""Summary of one run of main_runs.py: results_main/<run>/fair_<seed>.json -> r26_<run>_summary.txt and r26_<run>_long.csv."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_main"
LABEL = {"V1": "V1 window term", "V2": "V2 window + BMI", "V3": "V3 full DASH", "V4": "V4 BMI-trained critic",
         "DWL": "DWL"}
PAIRS = [("V2", "V1", "adding standardized BMI"), ("V3", "V2", "adding the HbA1c-trained critic"),
         ("V3", "V1", "BMI and critic together"), ("V4", "V2", "adding a BMI-trained critic"),
         ("V3", "V4", "HbA1c- vs BMI-trained critic"), ("V1", "DWL", "reference"),
         ("V2", "DWL", "reference"), ("V3", "DWL", "reference"), ("V4", "DWL", "reference")]
KINDS = ("gbm", "lin")


def load(run):
    runs = [json.loads(p.read_text()) for p in sorted((OUT / run).glob("fair_*.json"))]
    return sorted(runs, key=lambda r: r["seed"])


def describe(d):
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return dict(median=med, q1=q1, q3=q3, mean=float(np.mean(d)), npos=int((d > 0).sum()), nzero=int((d == 0).sum()))


def label(stats, n):
    """22.7 / 19.5 reading, scaled to n splits (20 and 10 of 30)."""
    g, l = stats["gbm"], stats["lin"]
    if all(s["median"] > 0 and s["mean"] > 0 and s["npos"] >= 2 * n / 3 for s in (g, l)):
        return "positive"
    if all(s["median"] < 0 and s["mean"] < 0 and s["npos"] <= n / 3 for s in (g, l)):
        return "negative"
    if all(abs(s["mean"]) < .01 and n * 11 / 30 <= s["npos"] <= n * 19 / 30 for s in (g, l)):
        return "none"
    return "mixed"


def pair_block(lines, long, V, rows, n, tag):
    for a, b, what in PAIRS:
        if a not in rows or b not in rows:
            continue
        st = {k: describe(V[k][a] - V[k][b]) for k in KINDS}
        lab = label(st, n) if what != "reference" else ""
        lines.append(f"{LABEL[a]} - {LABEL[b]} ({what}){' -> ' + lab if lab else ''}")
        for k in KINDS:
            s = st[k]
            lines.append(f"    FQE-{k}: {s['median']:+.3f} [{s['q1']:+.3f}, {s['q3']:+.3f}], mean {s['mean']:+.3f}, "
                         f"{s['npos']}/{n} ({s['nzero']} ties)")
            long.append(dict(block=tag, a=a, b=b, kind=k, label=lab, **s))


def value_block(lines, V, rows, n):
    lines.append(f"{'':26s}" + "".join(f"{k:>18s}" for k in KINDS))
    for m in rows:
        lines.append(f"{LABEL[m]:26s}" + "".join(
            f"{V[k][m].mean():12.3f} ({V[k][m].std(ddof=1) / np.sqrt(n):.3f})" for k in KINDS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["A", "S1", "S2"])
    a = ap.parse_args()
    runs = load(a.run)
    n = len(runs)
    rows = [m for m in ("V1", "V2", "V3", "V4", "DWL") if m in runs[0]["learners"]]
    lines = [f"Run {a.run}; cohort {runs[0]['cohort']}, mask {runs[0]['mask_mode']}; "
             f"{n} splits: {[r['seed'] for r in runs]}", ""]
    c18 = max(r["c18_state_max_abs_diff"] for r in runs)
    lines.append(f"Checks: C18 state max |diff| {c18:.1e} (asserted < 1e-9 in every split)"
                 + (f"; S2 table = A table in {sum(r.get('C18_same_table_as_A', False) for r in runs)}/{n}"
                    if a.run == "S2" else ""))
    ew = np.array([r["effective_aux_weight"] for r in runs])
    v4 = [r["v4_eligible_train"] for r in runs]
    lines.append(f"Effective aux weight (training split): median {np.median(ew):.3f} [{ew.min():.3f}, {ew.max():.3f}]")
    lines.append("V4 eligible training windows: median {:.0f} of {:.0f} [{}, {}]; decisions median {:.0f}".format(
        np.median([x["windows"] for x in v4]), np.median([x["windows_all"] for x in v4]),
        min(x["windows"] for x in v4), max(x["windows"] for x in v4), np.median([x["decisions"] for x in v4])))
    lines.append("")

    V = {k: {m: np.array([r["learners"][m][k]["V"] for r in runs]) for m in rows} for k in KINDS}
    lines.append("Test V, mean (SE) over splits (unrestricted):")
    value_block(lines, V, rows, n)
    lines.append("")
    long = []
    lines.append("Paired differences (per split): median [Q1, Q3], mean, n+ / n (ties):")
    pair_block(lines, long, V, rows, n, "unrestricted")
    lines.append("")

    if "restricted" in runs[0]["learners"][rows[0]]:
        for c in ("0.05", "0.10"):
            Vc = {k: {m: np.array([r["learners"][m]["restricted"][c][k]["V"] for r in runs]) for m in rows}
                  for k in KINDS}
            lines.append(f"Dose-support restriction c = {c} (estimated behaviour support; selection unchanged)")
            value_block(lines, Vc, rows, n)
            for m in rows:
                mv = np.array([r["learners"][m]["restricted"][c]["mass_moved_test"] for r in runs])
                fb = np.array([r["learners"][m]["restricted"][c]["fallback_share_test"] for r in runs])
                dg = {k: describe(Vc[k][m] - V[k][m]) for k in KINDS}
                lines.append(f"    {LABEL[m]:26s} mass moved {mv.mean():.3f} [{mv.min():.3f}, {mv.max():.3f}], "
                             f"fallback {fb.mean():.3f}; restricted - unrestricted: "
                             + ", ".join(f"{k} {dg[k]['median']:+.3f} (mean {dg[k]['mean']:+.3f})" for k in KINDS))
            pair_block(lines, long, Vc, rows, n, f"restricted_{c}")
            lines.append("")

    if a.run in ("S1", "S2") and (OUT / "A").exists():
        ref = {r["seed"]: r for r in load("A")}
        common = [r for r in runs if r["seed"] in ref]
        lines.append(f"Run {a.run} - run A per learner (same split; {len(common)} splits):")
        for m in rows:
            if m not in ref[common[0]["seed"]]["learners"]:
                continue
            st = {k: describe(np.array([r["learners"][m][k]["V"] - ref[r["seed"]]["learners"][m][k]["V"]
                                        for r in common])) for k in KINDS}
            lines.append(f"  {LABEL[m]:26s} " + "; ".join(
                f"{k} {st[k]['median']:+.3f} [{st[k]['q1']:+.3f}, {st[k]['q3']:+.3f}] mean {st[k]['mean']:+.3f}"
                for k in KINDS))
        lines.append("")

    lines.append("Selected settings (V1 scale = lambda_win / .2; V2-V4 scale = lambda_dc_aux):")
    for m in rows:
        sel = [r["learners"][m]["selected"] for r in runs]
        phis = Counter(round(s["phi"], 3) for s in sel)
        sc = Counter(s["s"] for s in sel if "s" in s)
        bs = Counter(s["b"] for s in sel)
        edge = sum(np.isclose(s["phi"], .05) or np.isclose(s["phi"], 4.8) for s in sel)
        sedge = sum(s.get("s") in (1., 128.) for s in sel)
        lines.append(f"  {LABEL[m]}: phi {dict(sorted(phis.items()))} (edge {edge}/{n}); scale {dict(sorted(sc.items()))}"
                     f" (edge {sedge}/{n}); b {dict(sorted(bs.items()))}")
    lines.append("")
    lines.append("Rare-dose share: mean over test steps of sum_a pi_K(a|s) 1{p_hat(a|s) < c}; mean [min, max]")
    for c in ("0.05", "0.10"):
        lines.append(f"  c = {c}")
        for m in rows:
            x = np.array([r["learners"][m]["rare"][c] for r in runs])
            lines.append(f"    {LABEL[m]:26s} {x.mean():.3f} [{x.min():.3f}, {x.max():.3f}]")
        for refname in ("behaviour_policy", "logged"):
            x = np.array([r["rare_reference"][refname][c] for r in runs])
            lines.append(f"    {'ref: ' + refname:26s} {x.mean():.3f} [{x.min():.3f}, {x.max():.3f}]")
    lines.append("")
    lines.append("Mean recommended code on test (0-5 = 2.5-15 mg): " + ", ".join(
        f"{LABEL[m]} {np.mean([r['learners'][m]['mean_code_test'] for r in runs]):.2f}" for m in rows))
    cal = [next(r["learners"][m]["calibrator"]["coef"] for m in rows if "calibrator" in r["learners"][m])
           for r in runs if any("calibrator" in r["learners"][m] for m in rows)]
    if cal:
        lines.append(f"Orientation slope (observed decisions): sign + in {sum(x > 0 for x in cal)}/{len(cal)} splits")

    text = "\n".join(lines)
    (OUT / f"r26_{a.run}_summary.txt").write_text(text + "\n")
    with open(OUT / f"r26_{a.run}_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long[0]))
        w.writeheader()
        w.writerows(long)
    print(text)


if __name__ == "__main__":
    main()
