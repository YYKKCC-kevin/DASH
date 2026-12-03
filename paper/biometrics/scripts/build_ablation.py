#!/usr/bin/env python3
"""Component ablation in the simulation, N = 1000: figure and table from evidence/ablation_52."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REV = Path(__file__).resolve().parents[1]
OUT = REV / "evidence" / "ablation_52"
RHOS, SETS, K = (1.0, .8, .6, .4, .2), ("Linear", "Nonlinear"), 50

x = pd.read_csv(OUT / "seed_values.csv")
al = pd.read_csv(OUT / "alpha.csv")
cnt = x.groupby(["setting", "rho", "method"]).seed.nunique()
assert cnt.min() == K and cnt.max() == K, cnt[cnt != K]

summ = x.groupby(["setting", "rho", "method"]).V.agg(mean="mean", se=lambda v: v.std(ddof=1) / np.sqrt(len(v)),
                                                    sd=lambda v: v.std(ddof=1)).reset_index()
summ.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
w = x.pivot_table(index=["setting", "rho", "seed"], columns="method", values="V")
pair = []
for (st, rho), g in w.groupby(level=[0, 1]):
    for m in ("CRIT", "AUXQ", "GRID", "AUX", "DWL"):
        dv = g["DASH"] - g[m]
        pair.append(dict(setting=st, rho=rho, vs=m, mean=dv.mean(), se=dv.std(ddof=1) / np.sqrt(len(dv)),
                         better=int((dv > 1e-9).sum()), worse=int((dv < -1e-9).sum()),
                         alpha0=int((al[(al.setting == st) & np.isclose(al.rho, rho)].alpha == 0).sum())))
P = pd.DataFrame(pair)
P.to_csv(OUT / "paired.csv", index=False, float_format="%.6g")

# ------------------------------------------------------------------ figure: value against rho, one panel per mechanism
INK, MUTED = "#222222", "#6b6b6b"
STY = {  # IDR family solid blues as in the main figures; variants dashed
    "DASH": dict(c="#0b3c8c", ls="-", m="o", lab="DASH-IDR"),
    "AUX": dict(c="#2f7fd6", ls="-", m="s", lab="AUX-IDR (no shaping)"),
    "DWL": dict(c="#7db4ec", ls="-", m="^", lab="DWL-IDR"),
    "CRIT": dict(c="#3a8f3a", ls=(0, (4, 1.6)), m="D", lab="Critic only (no auxiliary reward)"),
    "AUXQ": dict(c="#e08a00", ls=(0, (4, 1.6)), m="v", lab="Auxiliary critic (no primary anchoring)"),
    "GRID": dict(c="#d1497a", ls=(0, (4, 1.6)), m="P", lab="Discretized dose"),
}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
S = summ.set_index(["setting", "method", "rho"])
# small markers, a small horizontal offset per method, and the 1 SE bars drawn above every line and
# marker, so the bar of each point is visible even where it is shorter than a marker
OFF = dict(zip(STY, np.linspace(-.016, .016, len(STY))))
for ax, st in zip(axes, SETS):
    for m, sty in STY.items():
        mu = np.array([S.loc[(st, m, r), "mean"] for r in RHOS])
        se = np.array([S.loc[(st, m, r), "se"] for r in RHOS])                 # 1 SE
        xx = np.array(RHOS) + OFF[m]
        z = 6 if m == "DASH" else 3                                            # DASH on top: the auxiliary critic overlaps it
        ax.plot(xx, mu, color=sty["c"], ls=sty["ls"], marker=sty["m"], ms=2.4, lw=1.3, mec="white", mew=.35,
                label=sty["lab"], zorder=z)
        # three layers as in build_simulation.sebar: white outline of the bar, the marker again, the coloured bar
        ax.errorbar(xx, mu, yerr=se, fmt="none", ecolor="white", elinewidth=1.85, capsize=2.35, capthick=1.85,
                    zorder=20 + z / 10 - .2)
        ax.plot(xx, mu, ls="none", marker=sty["m"], ms=2.4, color=sty["c"], mec="white", mew=.35, zorder=20 + z / 10 - .1)
        ax.errorbar(xx, mu, yerr=se, fmt="none", ecolor=sty["c"], elinewidth=.75, capsize=2.0, capthick=.75,
                    zorder=20 + z / 10)
    ax.set_title(f"{st} mechanism", fontsize=8.5, color=INK)
    ax.set_xlabel(r"$\rho$")
    ax.set_xticks(RHOS)
    ax.invert_xaxis()
    ax.grid(axis="y", lw=.4, alpha=.35)
axes[0].set_ylabel("Mean fixed-state primary reward")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(.5, -.01))
fig.tight_layout(rect=(0, .14, 1, 1))
fig.savefig(REV / "assets" / "ablation_52.pdf", bbox_inches="tight")
fig.savefig(REV / "assets" / "ablation_52.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ table: mean (SE) and DASH - variant
LAB = {"DASH": "DASH-IDR", "AUX": "AUX-IDR (no shaping)", "DWL": "DWL-IDR", "CRIT": "Critic only",
       "AUXQ": "Auxiliary critic", "GRID": "Discretized dose"}
lines = [r"\begin{tabular}{l" + "c" * len(RHOS) + "}", r"\toprule",
         "Learner & " + " & ".join(f"$\\rho={r:g}$" for r in RHOS) + r"\\"]
Pi = P.set_index(["setting", "vs", "rho"])
for st in SETS:
    lines += [r"\midrule", rf"\multicolumn{{{len(RHOS) + 1}}}{{l}}{{\textit{{{st} mechanism}}}}\\"]
    for m in ("DASH", "CRIT", "AUXQ", "GRID", "AUX", "DWL"):        # mean (SE); paired difference on the line below
        lines.append(LAB[m] + " & " + " & ".join(f"{S.loc[(st, m, r), 'mean']:.2f} ({S.loc[(st, m, r), 'se']:.2f})"
                                                 for r in RHOS) + r"\\")
        if m != "DASH":
            q = [Pi.loc[(st, m, r)] for r in RHOS]
            lines.append(" & " + " & ".join(r"{\footnotesize " + f"[{z['mean']:+.2f}; {int(z['better'])}]".replace("-", "$-$") + "}"
                                            for z in q) + r"\\[1pt]")
    lines.append(r"\addlinespace[2pt]")
    lines.append(r"\multicolumn{1}{l}{\footnotesize Seeds with $\alpha_{\mathrm{sh}}=0$} & "
                 + " & ".join(str(int(Pi.loc[(st, "CRIT", r), "alpha0"])) for r in RHOS) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(REV / "tables" / "ablation_52.tex").write_text("% Generated by scripts/build_ablation.py\n" + "\n".join(lines) + "\n")
for st in SETS:
    print(st)
    print(P[P.setting == st].pivot_table(index="vs", columns="rho", values="mean").round(2).to_string())
    print(P[P.setting == st].pivot_table(index="vs", columns="rho", values="better").to_string())
print("alpha = 0 seeds", P[P.vs == "CRIT"].set_index(["setting", "rho"]).alpha0.to_dict())
