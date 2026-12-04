#!/usr/bin/env python3
"""Main simulation figures and tables from evidence/sim_51/seed_values.csv.

python build_simulation.py --evidence sim_51 --tag sim51 --main "Linear:100,Nonlinear:1000" --grid-separate --value-bar se --all-bars
  -> assets/sim51_*.{pdf,png}, tables/sim51_*.tex"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REV = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--evidence", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--gap-n", type=int, default=1000)
ap.add_argument("--main-rhos", default="1,.6,.2")
ap.add_argument("--main", default="", help='2x2 main figure, e.g. "Linear:100,Nonlinear:1000"')
ap.add_argument("--grid-separate", action="store_true", help="Grid-SOWL and Grid-SAL as two methods")
ap.add_argument("--value-bar", choices=["se", "sd"], default="se",
                help="bars on the reward (value) figures: 1 SE or 1 SD over seeds")
ap.add_argument("--all-bars", action="store_true",
                help="a capped +-1 bar at every point of every method, Observed and Oracle included")
a = ap.parse_args()
EV = REV / "evidence" / a.evidence
RHOS, NS, SETS = (1.0, .8, .6, .4, .2), (100, 500, 1000, 5000), ("Linear", "Nonlinear")
MAIN = tuple(float(r) for r in a.main_rhos.split(","))

X = pd.read_csv(EV / "seed_values.csv")
if "design" in X.columns:
    X = X[X.design == "mix2"].drop(columns="design")
assert X.groupby(["setting", "method", "rho", "N"], dropna=False).seed.nunique().eq(50).all()
if a.grid_separate:                                         # tuned, two different methods
    GRIDM = ["Grid-SOWL", "Grid-SAL"]
else:
    X["method"] = X.method.replace({"Grid-SOWL": "Grid-SOWL/SAL"})
    assert np.allclose(X[X.method == "Grid-SOWL/SAL"].V.values, X[X.method == "Grid-SAL"].V.values)   # identical arms
    X = X[X.method != "Grid-SAL"]
    GRIDM = ["Grid-SOWL/SAL"]
AUXDEP = ("DASH", "AUX")                                    # only these depend on rho; DWL is identical across rho

S = X.groupby(["setting", "rho", "N", "method"], dropna=False).V.agg(mean="mean", se="sem", sd="std", n="count").reset_index()
w = X[X.method.isin(["DASH", "DWL", "AUX"])].pivot_table(index=["setting", "rho", "N", "seed"], columns="method", values="V")
G = []
for (st, rho, N), h in w.groupby(level=["setting", "rho", "N"]):
    for o in ("DWL", "AUX"):
        d = h.DASH - h[o]
        G.append(dict(setting=st, rho=rho, N=N, vs=o, mean=d.mean(), se=d.sem(), better=int((d > 0).sum()),
                      worse=int((d < 0).sum()), n=len(d), p=stats.ttest_1samp(d, 0.0).pvalue if d.std() > 0 else 1.0))
G = pd.DataFrame(G)
S.round(4).to_csv(EV / f"{a.tag}_summary.csv", index=False)
G.round(5).to_csv(EV / f"{a.tag}_gaps.csv", index=False)


def val(st, rho, N, m):
    s = S[(S.setting == st) & (S.N == N) & (S.method == m)]
    s = s[s.rho == (rho if m in AUXDEP else 1.0)] if m in AUXDEP + ("DWL",) else s[s.rho.isna()]
    assert len(s) == 1, (st, rho, N, m, len(s))
    return float(s["mean"].iloc[0]), float(s.se.iloc[0])


def vbar(st, rho, N, m):
    """(mean, bar half-length) for the reward figures: 1 SE or 1 SD over the 50 seeds (--value-bar)."""
    s = S[(S.setting == st) & (S.N == N) & (S.method == m)]
    s = s[s.rho == (rho if m in AUXDEP else 1.0)] if m in AUXDEP + ("DWL",) else s[s.rho.isna()]
    assert len(s) == 1, (st, rho, N, m, len(s))
    return float(s["mean"].iloc[0]), float(s[a.value_bar].iloc[0])


# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, INK2, GRID = "#1b1b1a", "#5b5a56", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": .6, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
# IDR learners: one blue family, solid, told apart by lightness and marker; comparators: other hues, dashed;
# observed doses: grey dash-dot; oracle: black dotted.
METH = ["DASH", "AUX", "DWL", "L-O", "K-O"] + GRIDM + ["Broadcast-Q", "Behaviour", "Oracle"]
LAB = {"Behaviour": "Observed", "DASH": "DASH-IDR", "AUX": "AUX-IDR", "DWL": "DWL-IDR"}
COL = {"DASH": "#0b3c8c", "AUX": "#2f7fd6", "DWL": "#7db4ec", "L-O": "#e08a00", "K-O": "#d1497a",
       "Grid-SOWL/SAL": "#3a8f3a", "Grid-SOWL": "#3a8f3a", "Grid-SAL": "#7a9a01", "Broadcast-Q": "#7b5ad1",
       "Behaviour": "#8a8984", "Oracle": INK}
MK = {"DASH": "o", "AUX": "D", "DWL": "^", "L-O": "s", "K-O": "P", "Grid-SOWL/SAL": "X", "Grid-SOWL": "X",
      "Grid-SAL": "d", "Broadcast-Q": "v",
      "Behaviour": "h", "Oracle": "*"}
LS = {m: "-" for m in ("DASH", "AUX", "DWL")}
LS.update({m: (0, (4, 1.6)) for m in ("L-O", "K-O", "Grid-SOWL/SAL", "Grid-SOWL", "Grid-SAL", "Broadcast-Q")})
LS.update({"Behaviour": (0, (5, 1.5, 1, 1.5)), "Oracle": (0, (1, 1.2))})
LW = {"DASH": 1.8, "AUX": 1.4, "DWL": 1.4, "Behaviour": 1.1, "Oracle": 1.2}
ZO = {"DASH": 8, "AUX": 7, "DWL": 6}
DX = dict(zip(METH[:-2], np.linspace(.94, 1.06, len(METH) - 2)))
DX.update(Behaviour=1.0, Oracle=1.0)
# under --all-bars the markers are small and the SE bars are drawn above every line and marker, so the
# bar of each point stays visible even where one SE is shorter than a full-size marker
BIG = not a.all_bars
MSV = {"DASH": 4.2, "_": 3.6} if BIG else {"DASH": 2.4, "_": 2.0}          # values figures
MSL = {"DASH": 4.2, "_": 3.8} if BIG else {"DASH": 3.0, "_": 2.6}          # legend handles
MSG = 4 if BIG else 2.4                                                     # gap figures
MEW = .6 if BIG else .35
BAR = dict(elinewidth=.8, capsize=1.6, capthick=.8) if BIG else dict(elinewidth=.75, capsize=2.0, capthick=.75)
ZBAR = 3 if BIG else 20


def sebar(ax, x, y, e, color, z, marker, ms, mec="white"):
    """--all-bars: a capped +-1 SE bar above everything.  Drawn in three layers, a white outline of the bar, the point's
    marker again, then the bar in the method's colour, so that a bar shorter than the line width still reads as a bar
    (two caps) and the marker is not lost under the outline."""
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor="white", elinewidth=BAR["elinewidth"] + 1.1,
                capsize=BAR["capsize"] + .35, capthick=BAR["capthick"] + 1.1, zorder=z - .2)
    ax.plot(x, y, ls="none", marker=marker, ms=ms, color=color, mec=mec, mew=MEW, zorder=z - .1)
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor=color, zorder=z, **BAR)


MEC = {"Oracle": INK}                                       # oracle star keeps its own edge on the dotted line


def handle(m):
    return Line2D([], [], color=COL[m], lw=LW.get(m, 1.1), ls=LS[m], marker=MK[m], ms=MSL.get(m, MSL["_"]),
                  mec=MEC.get(m, "white"), mew=MEW, label=LAB.get(m, m))


def values_figure(rhos, path):
    fig, axes = plt.subplots(2, len(rhos), figsize=(7.4, 5.4) if len(rhos) > 3 else (6.4, 5.0), sharex=True,
                             sharey="row", squeeze=False)
    for i, st in enumerate(SETS):
        ylo = min(vbar(st, r, n, m)[0] - (vbar(st, r, n, m)[1] if m not in ("Oracle", "Behaviour") else 0)
                  for r in RHOS for n in NS for m in METH)
        yhi = max(max(vbar(st, r, n, "Oracle")[0], max(sum(vbar(st, r, n, m)) for m in METH[:-2]))
                  for r in RHOS for n in NS)
        for j, rho in enumerate(rhos):
            ax = axes[i, j]
            for m in reversed(METH):
                mv = np.array([vbar(st, rho, n, m) for n in NS])
                xx = np.array(NS) * DX[m]
                if a.all_bars:
                    sebar(ax, xx, mv[:, 0], mv[:, 1], COL[m], ZBAR + ZO.get(m, 4) / 10, MK[m], MSV.get(m, MSV["_"]),
                          MEC.get(m, "white"))
                elif m not in ("Oracle", "Behaviour"):
                    ax.vlines(xx, mv[:, 0] - mv[:, 1], mv[:, 0] + mv[:, 1], color=COL[m], lw=.8, zorder=3)
                ax.plot(xx, mv[:, 0], color=COL[m], lw=LW.get(m, 1.1), ls=LS[m], marker=MK[m],
                        ms=MSV.get(m, MSV["_"]), mec=MEC.get(m, "white"), mew=MEW, zorder=ZO.get(m, 4))
            ax.set_xscale("log"); ax.set_xticks(NS); ax.minorticks_off()
            ax.set_xticklabels([f"{n // 1000}k" if n >= 1000 else str(n) for n in NS])
            ax.set_xlim(85, 6000); ax.set_ylim(np.floor(ylo / 5) * 5 - 1, yhi + 1.5)
            ax.tick_params(axis="x", labelsize=6.5 if len(rhos) > 3 else 7.5)
            ax.grid(axis="y", color=GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{st}, $\\rho$ = {rho:g}", color=INK, fontsize=8.5, loc="left")
            if i == 1:
                ax.set_xlabel("Subjects $N$")
            if j == 0:
                ax.set_ylabel("Mean test primary reward")
    fig.tight_layout(rect=(0, 0, 1, .91 if len(rhos) > 3 else .9))
    # two legend rows: IDR learners + references on top, comparators below (matplotlib fills column by column)
    order = (["DASH", "L-O", "AUX", "K-O", "DWL", "Grid-SOWL", "Behaviour", "Grid-SAL", "Oracle", "Broadcast-Q"]
             if a.grid_separate else
             ["DASH", "L-O", "AUX", "K-O", "DWL", "Grid-SOWL/SAL", "Behaviour", "Broadcast-Q", "Oracle"])
    fig.legend(handles=[handle(m) for m in order], loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=5,
               frameon=False, fontsize=7.5, handlelength=2.6 if len(rhos) > 3 else 2.3,
               columnspacing=1.6 if len(rhos) > 3 else 1.1, handletextpad=.5)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


GCOL = {"DWL": "#c0392b", "AUX": "#e8a317"}
GMK = {"DWL": "o", "AUX": "s"}
GLS = {"DWL": "-", "AUX": (0, (4, 1.6))}


def gap_one_n(N, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharex=True, squeeze=False)
    for j, st in enumerate(SETS):
        ax = axes[0, j]; ax.axhline(0, color=INK2, lw=.8, zorder=1)
        for o, dx in (("DWL", -.006), ("AUX", .006)):
            h = G[(G.setting == st) & (G.vs == o) & (G.N == N)].set_index("rho").reindex(sorted(RHOS))
            xx = np.array(sorted(RHOS)) + dx
            if a.all_bars:
                sebar(ax, xx, h["mean"], h.se, GCOL[o], ZBAR, GMK[o], MSG)
            else:
                ax.vlines(xx, h["mean"] - h.se, h["mean"] + h.se, color=GCOL[o], lw=.9, zorder=3)
            ax.plot(xx, h["mean"], color=GCOL[o], lw=1.5, ls=GLS[o], marker=GMK[o], ms=MSG, mec="white", mew=MEW, zorder=4,
                    label=f"DASH-IDR $-$ {o}-IDR")
        ax.set_xticks(sorted(RHOS)); ax.set_xticklabels([f"{r:g}" for r in sorted(RHOS)])
        ax.set_xlim(.14, 1.06); ax.grid(axis="y", color=GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{st}, $N$ = {N}", color=INK, fontsize=8.5, loc="left")
        ax.set_xlabel("Auxiliary usefulness $\\rho$")
        if j == 0:
            ax.set_ylabel("Paired difference")
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=2,
               frameon=False, fontsize=7.5, handlelength=2.8)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def gap_all_n(path):
    NCOL = {100: "#86b6ef", 500: "#3987e5", 1000: "#1c5cab", 5000: "#0d366b"}
    NMK = {100: "o", 500: "s", 1000: "D", 5000: "^"}
    DXR = {100: -.012, 500: -.004, 1000: .004, 5000: .012}
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.9), sharex=True, squeeze=False)
    for i, st in enumerate(SETS):
        for j, o in enumerate(("DWL", "AUX")):
            ax = axes[i, j]; ax.axhline(0, color=INK2, lw=.8, zorder=1)
            g = G[(G.setting == st) & (G.vs == o)]
            for N in NS:
                h = g[g.N == N].set_index("rho").reindex(sorted(RHOS))
                xx = np.array(sorted(RHOS)) + DXR[N]
                if a.all_bars:
                    sebar(ax, xx, h["mean"], h.se, NCOL[N], ZBAR, NMK[N], 2.3)
                else:
                    ax.vlines(xx, h["mean"] - h.se, h["mean"] + h.se, color=NCOL[N], lw=.8, zorder=3)
                ax.plot(xx, h["mean"], color=NCOL[N], lw=1.4, marker=NMK[N], ms=3.8 if BIG else 2.3, mec="white",
                        mew=MEW, zorder=4,
                        label=f"$N$ = {N}")
            ax.set_xticks(sorted(RHOS)); ax.set_xticklabels([f"{r:g}" for r in sorted(RHOS)])
            ax.set_xlim(.14, 1.06); ax.grid(axis="y", color=GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{st}: DASH-IDR $-$ {o}-IDR", color=INK, fontsize=8.5, loc="left")
            if i == 1:
                ax.set_xlabel("Auxiliary usefulness $\\rho$")
            if j == 0:
                ax.set_ylabel("Paired difference")
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=4,
               frameon=False, fontsize=7.5)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def overlap_main(NN, path):
    """Left, the three IDR learners against rho (blue family, as in the values figure) with the Oracle
    and Observed reference lines; right, the two paired differences (red, yellow); one row per mechanism at its own N;
    titles name only the mechanism and N.  L-O and K-O are left out."""
    R = sorted(RHOS)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, st in enumerate(SETS):
        N = NN[st]
        ax = axes[i, 0]
        for m in ("DWL", "AUX", "DASH"):
            mv = np.array([vbar(st, r, N, m) for r in R])
            if BIG:
                ax.errorbar(R, mv[:, 0], yerr=mv[:, 1], color=COL[m], marker=MK[m], ms=4.2 if m == "DASH" else 3.8,
                            lw=LW[m], capsize=1.8, label=LAB[m], zorder=ZO[m], mec="white", mew=.6)
            else:
                ax.plot(R, mv[:, 0], color=COL[m], marker=MK[m], ms=MSL.get(m, MSL["_"]), lw=LW[m], label=LAB[m],
                        zorder=ZO[m], mec="white", mew=MEW)
                sebar(ax, R, mv[:, 0], mv[:, 1], COL[m], ZBAR + ZO[m] / 10, MK[m], MSL.get(m, MSL["_"]))
        orc = val(st, 1.0, N, "Oracle")[0]
        obs = val(st, 1.0, N, "Behaviour")[0]
        for m, v in (("Oracle", orc), ("Behaviour", obs)):
            ax.axhline(v, color=COL[m], ls=LS[m], lw=LW[m], zorder=2)
            ax.text(.16, v + .4, f"{LAB.get(m, m)} {v:.1f}", fontsize=6.8, color=INK2, va="bottom")
        ax.set_ylim(np.floor(obs / 5) * 5 - 1, orc + 2.5)
        ax.set_ylabel("Mean test primary reward")
        ax.set_title(f"{st}, $N$ = {N}", color=INK, fontsize=8.5, loc="left")
        ax = axes[i, 1]
        ax.axhline(0, color=INK2, lw=.8)
        for o in ("DWL", "AUX"):
            h = G[(G.setting == st) & (G.vs == o) & (G.N == N)].set_index("rho").reindex(R)
            if BIG:
                ax.errorbar(R, h["mean"], yerr=h.se, color=GCOL[o], marker=GMK[o], ls=GLS[o], ms=4, lw=1.6, capsize=1.8,
                            zorder=3, mec="white", mew=.5, label=f"DASH-IDR $-$ {o}-IDR")
            else:
                ax.plot(R, h["mean"], color=GCOL[o], marker=GMK[o], ls=GLS[o], ms=3.0, lw=1.6, zorder=3, mec="white",
                        mew=MEW, label=f"DASH-IDR $-$ {o}-IDR")
                sebar(ax, R, h["mean"], h.se, GCOL[o], ZBAR, GMK[o], 3.0)
        ax.set_ylabel("Paired difference")
        ax.set_title(f"{st}, $N$ = {N}: DASH-IDR gain", color=INK, fontsize=8.5, loc="left")
    for ax in axes.flat:
        ax.set_xticks(R); ax.set_xticklabels([f"{r:g}" for r in R]); ax.set_xlim(.14, 1.06)
        ax.grid(axis="y", color=GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Auxiliary usefulness $\\rho$")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.legend(h1[::-1] + h2, l1[::-1] + l2, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=5, frameon=False,
               fontsize=7.3, handlelength=2.2, columnspacing=1.2)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


values_figure(MAIN, REV / "assets" / f"{a.tag}_values.pdf")
values_figure(RHOS, REV / "assets" / f"{a.tag}_values_all.pdf")
if a.main:                                                         # e.g. "Linear:100,Nonlinear:1000"
    overlap_main({k: int(v) for k, v in (p.split(":") for p in a.main.split(","))}, REV / "assets" / f"{a.tag}_main.pdf")
gap_one_n(a.gap_n, REV / "assets" / f"{a.tag}_gap.pdf")
gap_all_n(REV / "assets" / f"{a.tag}_gap_allN.pdf")

# ------------------------------------------------------------------ tables
TAB = REV / "tables"
ROWS = ["DASH", "AUX", "DWL", "L-O", "K-O"] + GRIDM + ["Broadcast-Q", "Behaviour", "Oracle"]
TLAB = {"DASH": "DASH-IDR", "AUX": "AUX-IDR", "DWL": "DWL-IDR", "Behaviour": "Observed doses"}


def cell(m, s):
    return f"{m:.2f} ({s:.2f})"


lines = [r"\begin{tabular}{l" + "c" * len(RHOS) + "}", r"\toprule",
         "Method & " + " & ".join(f"$\\rho={r:g}$" for r in RHOS) + r"\\"]
for st in SETS:
    lines += [r"\midrule", rf"\multicolumn{{{len(RHOS) + 1}}}{{l}}{{\textit{{{st} mechanism}}}}\\"]
    for m in ROWS:
        if m in AUXDEP:
            lines.append(TLAB[m] + " & " + " & ".join(cell(*val(st, r, 1000, m)) for r in RHOS) + r"\\")
        else:
            lines.append(TLAB.get(m, m) + rf" & \multicolumn{{{len(RHOS)}}}{{c}}{{{cell(*val(st, 1.0, 1000, m))}}}\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / f"{a.tag}_n1000.tex").write_text("\n".join(lines) + "\n")

for st in SETS:
    lines = [r"\begin{tabular}{ll" + "c" * len(NS) + "}", r"\toprule",
             r"$\rho$ & Method & " + " & ".join(f"$N={n}$" for n in NS) + r"\\", r"\midrule"]
    for rho in RHOS:
        for m in AUXDEP:
            lines.append((f"{rho:g}" if m == "DASH" else "") + f" & {TLAB[m]} & "
                         + " & ".join(cell(*val(st, rho, n, m)) for n in NS) + r"\\")
        lines.append(r"\addlinespace[2pt]")
    lines.append(r"\midrule")
    for m in ROWS[2:]:
        lines.append(rf"all & {TLAB.get(m, m)} & " + " & ".join(cell(*val(st, 1.0, n, m)) for n in NS) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{a.tag}_full_{st.lower()}.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{lll" + "c" * len(NS) + "}", r"\toprule",
         r"Mechanism & Comparison & $\rho$ & " + " & ".join(f"$N={n}$" for n in NS) + r"\\"]
for st in SETS:
    lines.append(r"\midrule")
    for o in ("DWL", "AUX"):
        for k, rho in enumerate(RHOS):
            g = G[(G.setting == st) & (G.vs == o) & (G.rho == rho)].set_index("N")
            txt = [f"${g.loc[n, 'mean']:+.2f}$ ({g.loc[n, 'se']:.2f}) [{g.loc[n, 'better']}]" for n in NS]
            lines.append((st if (o == "DWL" and k == 0) else "") + " & " + (f"DASH $-$ {o}" if k == 0 else "")
                         + f" & {rho:g} & " + " & ".join(txt) + r"\\")
        if o == "DWL":
            lines.append(r"\addlinespace[2pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / f"{a.tag}_gaps.tex").write_text("\n".join(lines) + "\n")

for st in SETS:
    print(f"{st}: N = {a.gap_n} DASH - DWL", G[(G.setting == st) & (G.vs == "DWL") & (G.N == a.gap_n)].set_index("rho")["mean"].round(2).to_dict())
    print(f"{st}: N = {a.gap_n} DASH - AUX", G[(G.setting == st) & (G.vs == "AUX") & (G.N == a.gap_n)].set_index("rho")["mean"].round(2).to_dict())
    print(f"{st}: observed / oracle by N", {n: (round(val(st, 1, n, 'Behaviour')[0], 2), round(val(st, 1, n, 'Oracle')[0], 2)) for n in NS})
print(f"wrote assets/{a.tag}_{{values,values_all,gap,gap_allN}}.pdf, tables/{a.tag}_*.tex, evidence/{a.evidence}/{a.tag}_*.csv")
