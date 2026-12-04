#!/usr/bin/env python3
"""Panel (b) of Figure 1: paired gaps between DASH-IDR and DWL-IDR / AUX-IDR, from evidence/sim_51/seed_values.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence" / "sim_51"
CELLS = (("Linear", 100), ("Nonlinear", 1000))
RHOS = (.2, .4, .6, .8, 1.0)

X = pd.read_csv(EV / "seed_values.csv")
if "design" in X.columns:
    X = X[X.design == "mix2"].drop(columns="design")
w = X[X.method.isin(["DASH", "DWL", "AUX"])].pivot_table(index=["setting", "rho", "N", "seed"], columns="method",
                                                          values="V")
G = []
for (st, rho, N), h in w.groupby(level=["setting", "rho", "N"]):
    for o in ("DWL", "AUX"):
        d = h.DASH - h[o]
        G.append(dict(setting=st, rho=rho, N=N, vs=o, mean=d.mean(), se=d.sem(), n=len(d)))
G = pd.DataFrame(G)
ref = pd.read_csv(EV / "sim51_gaps.csv")
chk = G.merge(ref, on=["setting", "rho", "N", "vs"], suffixes=("", "_ref"))
assert len(chk) == len(G) == len(ref), (len(chk), len(G), len(ref))
assert (chk.n == 50).all() and np.allclose(chk["mean"], chk.mean_ref, atol=1e-4) and np.allclose(chk.se, chk.se_ref, atol=1e-4)

# style of build_simulation.py under --all-bars (the former Figure 1, right column)
INK, INK2, GRID = "#1b1b1a", "#5b5a56", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": .6, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
GCOL = {"DWL": "#c0392b", "AUX": "#e8a317"}
GMK = {"DWL": "o", "AUX": "s"}
GLS = {"DWL": "-", "AUX": (0, (4, 1.6))}
MEW, MS = .35, 3.0
BAR = dict(elinewidth=.75, capsize=2.0, capthick=.75)


def sebar(ax, x, y, e, color, marker):
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor="white", elinewidth=BAR["elinewidth"] + 1.1,
                capsize=BAR["capsize"] + .35, capthick=BAR["capthick"] + 1.1, zorder=19.8)
    ax.plot(x, y, ls="none", marker=marker, ms=MS, color=color, mec="white", mew=MEW, zorder=19.9)
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor=color, zorder=20, **BAR)


fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.45), squeeze=False)
for j, (st, N) in enumerate(CELLS):
    ax = axes[0, j]
    ax.axhline(0, color=INK2, lw=.8)
    for o in ("DWL", "AUX"):
        h = G[(G.setting == st) & (G.vs == o) & (G.N == N)].set_index("rho").reindex(RHOS)
        ax.plot(RHOS, h["mean"], color=GCOL[o], marker=GMK[o], ls=GLS[o], ms=MS, lw=1.6, zorder=3, mec="white",
                mew=MEW, label=f"DASH-IDR $-$ {o}-IDR")
        sebar(ax, RHOS, h["mean"], h.se, GCOL[o], GMK[o])
    ax.set_xticks(RHOS); ax.set_xticklabels([f"{r:g}" for r in RHOS]); ax.set_xlim(.14, 1.06)
    ax.grid(axis="y", color=GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{st}, $N$ = {N}", color=INK, fontsize=8.5, loc="left")
    ax.set_xlabel("Auxiliary usefulness $\\rho$")
    if j == 0:
        ax.set_ylabel("Paired difference")
fig.tight_layout(rect=(0, 0, 1, .86))
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=2,
           frameon=False, fontsize=7.5, handlelength=2.8)
out = ROOT / "assets" / "sim51_fig1_gaps.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
for st, N in CELLS:
    for o in ("DWL", "AUX"):
        h = G[(G.setting == st) & (G.vs == o) & (G.N == N)].set_index("rho").reindex(RHOS)
        print(f"{st} N={N} DASH-{o}: " + "  ".join(f"rho {r:g} {h.loc[r, 'mean']:+.2f} ({h.loc[r, 'se']:.2f})" for r in RHOS))
print("wrote", out)
