#!/usr/bin/env python3
"""Figures of the critic ablation.

python plot_critic.py --extract runs/critic_ablation   -> paper/biometrics/evidence/critic_54/seed_values.csv (every arm, per seed)
python plot_critic.py                                -> paper/biometrics/assets/critic_54_{values,diff}.{pdf,png}
Values: mean test primary reward against N.  Differences: paired P - A0, A - A0 and P - A.  Means over 50 seeds; bars are
one Monte Carlo standard error (paired for differences)."""
import argparse
import glob
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper" / "biometrics"
VALUES = PAPER / "evidence" / "critic_54" / "seed_values.csv"
SETS, CONDS, NS = ("Linear", "Nonlinear"), ("aligned", "b1.2"), (100, 500, 1000)
ARMS = ["Observed", "Oracle", "BC", "DWL", "AUX", "A0", "P", "A"]


def extract(d):
    rows = ["setting,cond,N,seed,arm,V,r_R,r_out"]
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        j = json.load(open(f))
        for k in ARMS:
            r = j["res"][k]
            rows.append(f"{j['setting']},{j['cond']},{j['N']},{j['seed']},{k},{r['V']:.6f},{r['r_R']:.6f},{r['r_out']:.6f}")
    VALUES.write_text("\n".join(rows) + "\n")
    print(len(rows) - 1, "rows ->", VALUES)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd

    INK, INK2, GRID = "#1b1b1a", "#5b5a56", "#e4e3df"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": .6, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    X = pd.read_csv(VALUES)
    assert X.groupby(["setting", "cond", "N", "arm"]).seed.nunique().eq(50).all() and len(X) == 600 * len(ARMS)
    W = X.pivot_table(index=["setting", "cond", "N", "seed"], columns="arm", values="V").reset_index()
    CT = {"aligned": "auxiliary aligned", "b1.2": "auxiliary biased in $R$"}

    def axis(ax, st, cond, bottom):
        ax.set_xscale("log"); ax.set_xticks(NS); ax.minorticks_off(); ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlim(80, 1250)
        ax.grid(axis="y", color=GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{st}, {CT[cond]}", color=INK, fontsize=8.5, loc="left")
        if bottom:
            ax.set_xlabel("Subjects $N$")

    def save(fig, name):
        out = PAPER / "assets" / name
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
        print("wrote", out.with_suffix(".png"))

    # values
    M = ["P", "A", "A0", "DWL", "Observed", "Oracle"]
    LAB = {"P": "DASH-IDR", "A": "Auxiliary critic", "A0": "No critic ($\\alpha_{\\mathrm{sh}}=0$)",
           "DWL": "DWL-IDR", "Observed": "Observed", "Oracle": "Oracle"}
    COL = {"P": "#0b3c8c", "A": "#d1497a", "A0": "#e08a00", "DWL": "#7db4ec", "Observed": "#8a8984", "Oracle": INK}
    MK = {"P": "o", "A": "s", "A0": "D", "DWL": "^", "Observed": None, "Oracle": None}
    LS = {"P": "-", "A": "-", "A0": "-", "DWL": "-", "Observed": (0, (5, 1.5, 1, 1.5)), "Oracle": (0, (1, 1.2))}
    DX = {"P": .97, "A": 1.0, "A0": 1.03, "DWL": 1.0, "Observed": 1.0, "Oracle": 1.0}
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2), sharex=True, sharey=True)
    for i, st in enumerate(SETS):
        for k, cond in enumerate(CONDS):
            ax = axes[i, k]
            c = W[(W.setting == st) & (W.cond == cond)]
            for m in reversed(M):
                g = c.groupby("N")[m]
                mu, se = g.mean().reindex(NS).to_numpy(), g.sem().reindex(NS).to_numpy()
                xx = np.array(NS) * DX[m]
                if MK[m] is None:
                    ax.plot(xx, mu, color=COL[m], lw=1.1, ls=LS[m], zorder=2)
                    continue
                ax.errorbar(xx, mu, yerr=se, fmt="none", ecolor=COL[m], elinewidth=.8, capsize=1.6, capthick=.8, zorder=5)
                ax.plot(xx, mu, color=COL[m], lw=1.9 if m == "P" else 1.4, marker=MK[m], ms=4.2 if m == "P" else 3.6,
                        mec="white", mew=.5, zorder=8 if m == "P" else 4)
            axis(ax, st, cond, i == 1)
            if k == 0:
                ax.set_ylabel("Mean test primary reward")
    fig.tight_layout(rect=(0, 0, 1, .88))
    hs = [Line2D([], [], color=COL[m], lw=1.6 if MK[m] else 1.1, ls=LS[m], marker=MK[m], ms=3.8, mec="white",
                 label=LAB[m]) for m in M]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=7.5,
               handlelength=2.6, columnspacing=1.4)
    save(fig, "critic_54_values")

    # paired differences
    D = [("P", "A0", "#0b3c8c", "o", "DASH-IDR $-$ no critic"),
         ("A", "A0", "#d1497a", "s", "auxiliary critic $-$ no critic"),
         ("P", "A", "#7b5ad1", "v", "DASH-IDR $-$ auxiliary critic")]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0), sharex=True, sharey="row")
    for i, st in enumerate(SETS):
        for k, cond in enumerate(CONDS):
            ax = axes[i, k]
            ax.axhline(0, color=INK2, lw=.8, zorder=1)
            c = W[(W.setting == st) & (W.cond == cond)]
            for q, (x, y, col, mk, _) in enumerate(D):
                g = (c[x] - c[y]).groupby(c.N)
                mu, se = g.mean().reindex(NS).to_numpy(), g.sem().reindex(NS).to_numpy()
                xx = np.array(NS) * (1 + (q - 1) * .03)
                ax.errorbar(xx, mu, yerr=se, fmt="none", ecolor=col, elinewidth=.8, capsize=1.6, capthick=.8, zorder=5)
                ax.plot(xx, mu, color=col, lw=1.6, marker=mk, ms=3.8, mec="white", mew=.5, zorder=4)
            axis(ax, st, cond, i == 1)
            if k == 0:
                ax.set_ylabel("Paired difference")
    fig.tight_layout(rect=(0, 0, 1, .9))
    hs = [Line2D([], [], color=col, lw=1.6, marker=mk, ms=3.8, mec="white", label=lab) for _, _, col, mk, lab in D]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=7.5,
               handlelength=2.6, columnspacing=1.4)
    save(fig, "critic_54_diff")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", default=None)
    a = ap.parse_args()
    extract(a.extract) if a.extract else plot()
