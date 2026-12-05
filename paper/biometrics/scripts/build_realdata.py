#!/usr/bin/env python3
"""Tirzepatide tables and figures from the split-level fitted-Q values in experiments/tirzepatide/results_main.

Tables report the mean over 30 partitions with the standard deviation over partitions; figure bars are one conditional
Monte Carlo standard error (that standard deviation divided by sqrt(30)).  No model is refitted.
Figure 3 shows the paired component contrasts; the ablation tables give the probability moved by the support
restriction next to the restricted values."""
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parents[1] / "experiments" / "tirzepatide"
SEEDS = list(range(40, 70))
n = len(SEEDS)
KINDS = ("gbm", "lin")
CS = ("0.05", "0.10")

R29 = EXP / "results_main"
A = {s: json.loads((R29 / "A" / f"fair_{s}.json").read_text()) for s in SEEDS}
R = {s: json.loads((R29 / "r27" / f"fair_{s}.json").read_text()) for s in SEEDS}
for s in SEEDS:
    assert A[s]["cohort"] == "F" and A[s]["mask_mode"] == "mask" and A[s]["arm"] == "fair"
    assert R[s]["table_hash"] == A[s]["table_hash"], s
s26 = (R29 / "r26_A_summary.txt").read_text()
s27 = (R29 / "r27" / "r27_summary.txt").read_text()

# learner key -> (source, stored name)
SRC = {"DASH": ("A", "V3"), "V1": ("A", "V1"), "V2": ("A", "V2"), "V4": ("A", "V4"), "DWL": ("A", "DWL"),
       "Aux": ("R", "Aux"), "Grid-SOWL": ("R", "Grid-SOWL"), "Grid-SAL": ("R", "Grid-SAL"),
       "Broadcast-Q": ("R", "Broadcast-Q"), "L-O": ("R", "L-O"), "K-O": ("R", "K-O"), "BC": ("R", "BC")}
LEARNERS = ["DASH", "V1", "Aux", "Grid-SOWL", "Grid-SAL", "Broadcast-Q", "L-O", "K-O"]
COMPARATORS = LEARNERS[1:]
REFKEYS = ["DWL", "BC"]
LABEL = {"DASH": "DASH-IDR", "V1": "DWL-IDR", "Aux": "AUX-IDR", "Grid-SOWL": "Grid-SOWL", "Grid-SAL": "Grid-SAL",
         "Broadcast-Q": "Broadcast-Q", "L-O": "L-O", "K-O": "K-O", "DWL": "DWL-IDR, original", "BC": "BC"}
S27NAME = {"DASH": "DASH-IDR", "V1": "DWL-IDR", "Aux": "AUX-IDR", "Grid-SOWL": "Grid-SOWL", "Grid-SAL": "Grid-SAL",
           "Broadcast-Q": "Broadcast-Q", "L-O": "L-O", "K-O": "K-O", "DWL": "DWL (unweighted)", "BC": "BC"}


def entry(s, m):
    src, key = SRC[m]
    return (A if src == "A" else R)[s]["learners"][key]


def V(m, kind, setting="unrestricted"):
    return np.array([entry(s, m)[kind]["V"] if setting == "unrestricted" else
                     entry(s, m)["restricted"][setting][kind]["V"] for s in SEEDS])


def mse(m, kind, setting="unrestricted"):
    x = V(m, kind, setting)
    return x.mean(), x.std(ddof=1) / np.sqrt(n)


def msd(m, kind, setting="unrestricted"):
    """Mean and split SD over the 30 partitions (displayed); mse() is kept only for the summary checks."""
    x = V(m, kind, setting)
    return x.mean(), x.std(ddof=1)


def paired(a, b, kind, setting="unrestricted"):
    d = V(a, kind, setting) - V(b, kind, setting)
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return dict(d=d, med=med, q1=q1, q3=q3, mean=d.mean(), npos=int((d > 0).sum()))


def ranks(kind, setting="unrestricted"):
    M = np.column_stack([V(m, kind, setting) for m in LEARNERS])
    r = np.array([rankdata(-row) for row in M])                          # ties get the average rank
    return dict(zip(LEARNERS, r.mean(axis=0)))


# ---------------------------------------------------------------- checks against the R27 summary
for setting, head in (("unrestricted", "=== unrestricted (primary) ==="),
                      ("0.05", "=== dose-support restriction c = 0.05"), ("0.10", "=== dose-support restriction c = 0.10")):
    blk = s27[s27.index(head):]
    blk = blk[:blk.index("Mass moved") if "Mass moved" in blk else len(blk)]
    rk = {k: ranks(k, setting) for k in KINDS}
    for m in LEARNERS + REFKEYS:
        g = re.search(rf"\n{re.escape(S27NAME[m])}\s+([\d.]+) \(([\d.]+)\)\s+(\S+)\s+([\d.]+) \(([\d.]+)\)\s+(\S+)", blk).groups()
        for i, kind in enumerate(KINDS):
            mu, se = mse(m, kind, setting)
            assert (f"{mu:.3f}", f"{se:.3f}") == (g[3 * i], g[3 * i + 1]), (setting, m, kind)
            if m in LEARNERS:
                assert f"{rk[kind][m]:.2f}" == g[3 * i + 2], (setting, m, kind)
        if m == "DASH":
            continue
        line = re.search(rf"\n  {re.escape(S27NAME[m])}\s+gbm (.*?) \| lin (.*?)\n", blk).groups()
        for kind, txt in zip(KINDS, line):
            p = paired("DASH", m, kind, setting)
            want = f"{p['med']:+.3f} [{p['q1']:+.3f}, {p['q3']:+.3f}], {p['mean']:+.3f}, {p['npos']}/30"
            assert txt.strip() == want, (setting, m, kind, txt, want)

# ---------------------------------------------------------------- checks against the R26 run A summary (matched variants)
N26 = {"V1": "V1 window term", "V2": "V2 window + BMI", "DASH": "V3 full DASH", "V4": "V4 BMI-trained critic", "DWL": "DWL"}
CONTRASTS = [("V2", "V1"), ("DASH", "V2"), ("DASH", "V1"), ("V4", "V2"), ("DASH", "V4"), ("V1", "DWL"), ("DASH", "DWL")]


def check26(setting, text):
    for a, b in CONTRASTS:
        blk = text[text.index(f"{N26[a]} - {N26[b]}"):][:400]
        for kind in KINDS:
            p = paired(a, b, kind, setting)
            g = re.search(rf"FQE-{kind}: ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\], mean ([+-][\d.]+), (\d+)/30", blk).groups()
            assert g == (f"{p['med']:+.3f}", f"{p['q1']:+.3f}", f"{p['q3']:+.3f}", f"{p['mean']:+.3f}", str(p["npos"])), \
                (setting, a, b, kind, g)


check26("unrestricted", s26[s26.index("Paired differences (per split)"):s26.index("Dose-support restriction c = 0.05")])
check26("0.05", s26[s26.index("Dose-support restriction c = 0.05"):s26.index("Dose-support restriction c = 0.10")])
check26("0.10", s26[s26.index("Dose-support restriction c = 0.10"):])

rare = {m: {c: np.mean([entry(s, m)["rare"][c] for s in SEEDS]) for c in CS} for m in SRC}
moved = {m: {c: np.mean([entry(s, m)["restricted"][c]["mass_moved_test"] for s in SEEDS]) for c in CS} for m in SRC}
fallback = {m: {c: np.mean([entry(s, m)["restricted"][c]["fallback_share_test"] for s in SEEDS]) for c in CS} for m in SRC}
ref_rare = {ref: {c: np.mean([A[s]["rare_reference"][ref][c] for s in SEEDS]) for c in CS} for ref in ("behaviour_policy", "logged")}
for m in ("V1", "V2", "DASH", "V4", "DWL"):
    for c in CS:
        blk = s26[s26.index("Rare-dose share"):]
        blk = blk[blk.index(f"  c = {c}"):]
        assert f"{rare[m][c]:.3f}" == re.search(rf"\n\s+{re.escape(N26[m])}\s+([\d.]+) \[", blk).group(1), (m, c)

corr = list(csv.DictReader(open(R29 / "diag_corr_F.csv")))
for r in corr:                                       # the diagnostic's slope is run A's calibrator slope
    assert abs(float(r["slope"]) - A[int(r["seed"])]["learners"]["V3"]["calibrator"]["coef"]) < 1e-12


def f3(v):
    return "$0.000$" if abs(v) < 5e-4 else f"${v:+.3f}$"          # no signed zero in the tables


def iqr_cell(p):
    return f"{f3(p['med'])} [{f3(p['q1'])}, {f3(p['q3'])}]"


# ---------------------------------------------------------------- Web Table: all learners, unrestricted
rk = {k: ranks(k) for k in KINDS}
lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{FQE-gbm (primary)} & & \multicolumn{3}{c}{FQE-lin (check)}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){6-8}",
         r"Learner & $\widehat V$ (SD) & Rank & DASH $-$ learner: median [IQR], $n_+$ & "
         r"& $\widehat V$ (SD) & Rank & DASH $-$ learner: median [IQR], $n_+$\\", r"\midrule"]


def row(m, label, ranked=True):
    cells = [label]
    for i, kind in enumerate(KINDS):
        if i:
            cells.append("")
        mu, sd = msd(m, kind)
        cells += [f"{mu:.3f} ({sd:.3f})", f"{rk[kind][m]:.2f}" if ranked else "--"]
        if m == "DASH":
            cells.append("--")
        else:
            p = paired("DASH", m, kind)
            cells.append(f"{iqr_cell(p)}, {p['npos']}")
    return " & ".join(cells) + r"\\"


for m in LEARNERS:
    lines.append(row(m, LABEL[m]))
lines.append(r"\midrule")
lines.append(row("DWL", r"\emph{DWL-IDR, original implementation (reference)}", ranked=False))
lines.append(row("BC", r"\emph{Behavior cloning (reference)}", ranked=False))
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "tables" / "realdata_main.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Table 3 (c = .10) and its c = .05 web version
VAR = [("V1", r"Window term alone (DWL-IDR)"), ("V2", r"Window term $+$ primary-oriented, standardized BMI, $\alpha_{\mathrm{sh}}=0$"),
       ("DASH", r"Window term $+$ BMI $+$ HbA1c-trained critic (DASH-IDR)"),
       ("V4", r"Window term $+$ BMI $+$ BMI-trained critic")]
CLAB = [(("DASH", "V1"), "BMI and critic together (DASH-IDR $-$ DWL-IDR)"),
        (("V2", "V1"), "Adding primary-oriented, standardized BMI"), (("DASH", "V2"), "Adding the HbA1c-trained critic"),
        (("DASH", "V4"), "HbA1c- versus BMI-trained critic implementation")]


for m in ("V1", "V2", "DASH", "V4", "DWL"):
    for c in CS:
        assert abs(rare[m][c] - moved[m][c]) < 1e-9, (m, c)      # the restriction moves exactly the rare-dose probability


def ablation_table(c, fname):
    cl = c[1:]                                                   # "0.10" -> ".10"
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{All dose levels} & \multicolumn{3}{c}{Supported levels, $c=" + cl + r"$}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
             r"Variant & $\widehat V$ FQE-gbm (SD) & $\widehat V$ FQE-lin (SD) & Probability moved & $\widehat V$ FQE-gbm (SD) & "
             r"$\widehat V$ FQE-lin (SD)\\", r"\midrule"]
    for m, lab in VAR + [("DWL", r"\emph{DWL-IDR, original implementation}")]:
        cells = [lab]
        for setting in ("unrestricted", c):
            if setting == c:
                cells.append(f"{100 * moved[m][c]:.0f}\\%")
            for kind in KINDS:
                mu, sd = msd(m, kind, setting)
                cells.append(f"{mu:.3f} ({sd:.3f})")
        lines.append(" & ".join(cells) + r"\\")
    for setting, head in (("unrestricted", "Contrast, all dose levels"),
                          (c, r"Contrast, supported levels ($c=" + cl + r"$)")):
        lines += [r"\midrule", f"{head} & \\multicolumn{{2}}{{c}}{{FQE-gbm: median [IQR], $n_+$}} & "
                  r"\multicolumn{3}{c}{FQE-lin: median [IQR], $n_+$}\\", r"\midrule"]
        for (a_, b_), lab in CLAB:
            pg, pl = paired(a_, b_, "gbm", setting), paired(a_, b_, "lin", setting)
            lines.append(f"{lab} & \\multicolumn{{2}}{{c}}{{{iqr_cell(pg)}, {pg['npos']}}} & "
                         f"\\multicolumn{{3}}{{c}}{{{iqr_cell(pl)}, {pl['npos']}}}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "tables" / fname).write_text("\n".join(lines) + "\n")


ablation_table("0.10", "realdata_ablation.tex")
ablation_table("0.05", "realdata_ablation_c05.tex")

# ---------------------------------------------------------------- Web Table: every learner under the restriction
lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & & & \multicolumn{2}{c}{FQE-gbm (primary)} & \multicolumn{2}{c}{FQE-lin (check)}\\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Learner & Mass moved & Fallback & $\widehat V$ (SD) & DASH $-$ learner: median, $n_+$ & "
         r"$\widehat V$ (SD) & DASH $-$ learner: median, $n_+$\\"]
for c in CS:
    lines += [r"\midrule", f"\\multicolumn{{7}}{{l}}{{\\emph{{Supported levels, $c={c[1:]}$}}}}\\\\"]
    for m in LEARNERS + REFKEYS:
        lab = LABEL[m] + (" (reference)" if m in REFKEYS else "")
        cells = [lab if m not in REFKEYS else f"\\emph{{{lab}}}", f"{moved[m][c]:.3f}", f"{fallback[m][c]:.3f}"]
        for kind in KINDS:
            mu, sd = msd(m, kind, c)
            cells.append(f"{mu:.3f} ({sd:.3f})")
            cells.append("--" if m == "DASH" else (lambda p: f"{f3(p['med'])}, {p['npos']}")(paired("DASH", m, kind, c)))
        lines.append(" & ".join(cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "tables" / "realdata_restricted.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Web Table: every matched contrast, three settings
WLAB = [(("V2", "V1"), "Adding primary-oriented, standardized BMI"), (("DASH", "V2"), "Adding the HbA1c-trained critic"),
        (("V4", "V2"), "Adding a BMI-trained critic"), (("DASH", "V1"), "BMI and HbA1c-trained critic together"),
        (("DASH", "V4"), "HbA1c- versus BMI-trained critic implementation"), (("V1", "DWL"), "Window term versus original DWL-IDR"),
        (("DASH", "DWL"), "DASH-IDR versus original DWL-IDR")]
lines = [r"\begin{tabular}{lcc}", r"\toprule",
         r"Contrast & FQE-gbm: median [IQR], $n_+$ & FQE-lin: median [IQR], $n_+$\\"]
for setting, head in (("unrestricted", "All dose levels"), ("0.05", r"Supported levels, $c=.05$"),
                      ("0.10", r"Supported levels, $c=.10$")):
    lines += [r"\midrule", f"\\multicolumn{{3}}{{l}}{{\\emph{{{head}}}}}\\\\"]
    for (a, b), lab in WLAB:
        pg, pl = paired(a, b, "gbm", setting), paired(a, b, "lin", setting)
        lines.append(f"{lab} & {iqr_cell(pg)}, {pg['npos']} & {iqr_cell(pl)}, {pl['npos']}" + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "tables" / "realdata_contrasts.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figures
INK, MUTED, GRID, HI, LO = "#1f2328", "#57606a", "#d8dee4", "#2563eb", "#8c959f"
EV = {"gbm": "FQE-gbm (primary)", "lin": "FQE-lin (check)"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / f"{name}.png", dpi=200)
    fig.savefig(ROOT / "assets" / f"{name}.pdf")
    plt.close(fig)


REFS = [("DWL", "DWL-IDR, original\n(reference)"), ("BC", "BC (reference)")]
ROWS = [("unrestricted", "all dose levels"), ("0.10", "supported levels (≥ .10)")]
fig, axs = plt.subplots(2, 2, figsize=(9.6, 8.6), sharey=True)
for r_, (setting, rlab) in enumerate(ROWS):
    for c_, kind in enumerate(KINDS):
        ax = axs[r_, c_]
        order = LEARNERS[::-1]
        y = list(np.arange(len(order)))
        ry = [-1.2, -2.2]
        mean = np.array([mse(m, kind, setting)[0] for m in order])
        se = np.array([mse(m, kind, setting)[1] for m in order])                      # conditional Monte Carlo SE
        col = [HI if m == "DASH" else LO for m in order]
        ax.errorbar(mean, y, xerr=se, fmt="none", ecolor=col, elinewidth=2, capsize=0)
        ax.scatter(mean, y, s=46, c=col, zorder=3, edgecolor="white", linewidth=1.5)
        for yi, (mv, s_) in zip(y, zip(mean, se)):
            ax.text(mv + s_ + .004, yi, f"{mv:.3f}", va="center", fontsize=8.5,
                    color=INK if order[yi] == "DASH" else MUTED, fontweight="bold" if order[yi] == "DASH" else "normal")
        ax.axhline(-.6, color=MUTED, linewidth=.6)
        lo, hi = (mean - se).min(), (mean + se).max()
        for (m, _), yy in zip(REFS, ry):
            mu, s_ = mse(m, kind, setting)
            ax.errorbar([mu], [yy], xerr=[s_], fmt="none", ecolor=LO, elinewidth=1.5, capsize=0)
            ax.scatter([mu], [yy], s=46, facecolor="white", edgecolor=LO, linewidth=1.5, zorder=3)
            ax.text(mu + s_ + .004, yy, f"{mu:.3f}", va="center", fontsize=8.5, color=MUTED)
            lo, hi = min(lo, mu - s_), max(hi, mu + s_)
        ax.set_yticks(y + ry, [LABEL[m] for m in order] + [lab for _, lab in REFS])
        for lab in ax.get_yticklabels():
            if "reference" in lab.get_text():
                lab.set_color(MUTED)
        ax.set_title(f"{EV[kind]}: {rlab}", loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=.8); ax.set_axisbelow(True)
        if r_ == 1:
            ax.set_xlabel("Estimated HbA1c reduction per window\n(mean ± Monte Carlo SE over partitions)")
        ax.set_xlim(lo - .01, hi + .035)
save(fig, "realdata_values")

# main Figure 3: paired component contrasts, all dose levels (filled) and supported levels c = .10 (hollow)
FLAB = [(("DASH", "V1"), "BMI term and critic together\n(DASH-IDR − DWL-IDR)"), (("V2", "V1"), "Adding the BMI term"),
        (("DASH", "V2"), "Adding the HbA1c-trained critic"), (("DASH", "V4"), "HbA1c-trained −\nBMI-trained critic")]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
for ax, kind in zip(axs, KINDS):
    for yi, ((a_, b_), _) in enumerate(FLAB[::-1]):
        for setting, dy, filled in (("0.10", -.17, False), ("unrestricted", .17, True)):
            p = paired(a_, b_, kind, setting)
            ax.scatter(p["d"], np.full(n, yi + dy) + np.random.default_rng(yi).uniform(-.06, .06, n), s=8, color=LO,
                       alpha=.45, linewidth=0)
            ax.errorbar([p["med"]], [yi + dy], xerr=[[p["med"] - p["q1"]], [p["q3"] - p["med"]]], fmt="none",
                        ecolor=HI, elinewidth=2 if filled else 1.3, capsize=0, zorder=3)
            ax.scatter([p["med"]], [yi + dy], s=40 if filled else 30, zorder=4, linewidth=1.3,
                       facecolor=HI if filled else "white", edgecolor="white" if filled else HI)
            ax.text(1.0, yi + dy, f"{p['npos']}/{n}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=8, color=INK if filled else MUTED)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(FLAB)), [lab for _, lab in FLAB[::-1]])
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_title(EV[kind], loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=.8); ax.set_axisbelow(True)
h1 = axs[0].scatter([], [], s=40, facecolor=HI, edgecolor="white", label="all dose levels")
h2 = axs[0].scatter([], [], s=30, facecolor="white", edgecolor=HI, linewidth=1.3,
                    label="supported levels (estimated behavior probability ≥ .10)")
fig.supxlabel("Paired difference in estimated HbA1c reduction per window (percentage points)", y=.09, fontsize=10, color=INK)
fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, .1, .97, 1))
fig.savefig(ROOT / "assets" / "realdata_contrasts.png", dpi=200)
fig.savefig(ROOT / "assets" / "realdata_contrasts.pdf")
plt.close(fig)

# paired DASH-IDR - X: all dose levels (filled) and supported levels c = .10 (hollow)
comps = COMPARATORS + REFKEYS
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
for ax, kind in zip(axs, KINDS):
    order = comps[::-1]
    for yi, m in enumerate(order):
        for setting, dy, filled in (("0.10", -.17, False), ("unrestricted", .17, True)):
            p = paired("DASH", m, kind, setting)
            ax.scatter(p["d"], np.full(n, yi + dy) + np.random.default_rng(yi).uniform(-.06, .06, n), s=6, color=LO,
                       alpha=.35, linewidth=0)
            ax.errorbar([p["med"]], [yi + dy], xerr=[[p["med"] - p["q1"]], [p["q3"] - p["med"]]], fmt="none",
                        ecolor=HI, elinewidth=2 if filled else 1.3, capsize=0, zorder=3)
            ax.scatter([p["med"]], [yi + dy], s=40 if filled else 30, zorder=4, linewidth=1.3,
                       facecolor=HI if filled else "white", edgecolor="white" if filled else HI)
            ax.text(1.0, yi + dy, f"{p['npos']}/{n}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=8, color=INK if filled else MUTED)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(order)), [LABEL[m] + (" (ref.)" if m in REFKEYS else "") for m in order])
    ax.set_title(EV[kind], loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=.8); ax.set_axisbelow(True)
h1 = axs[0].scatter([], [], s=40, facecolor=HI, edgecolor="white", label="all dose levels")
h2 = axs[0].scatter([], [], s=30, facecolor="white", edgecolor=HI, linewidth=1.3,
                    label="supported levels (estimated behavior probability ≥ .10)")
fig.supxlabel("DASH-IDR − comparator: partitions (dots), median with IQR", y=.075, fontsize=10, color=INK)
fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, .09, .97, 1))
fig.savefig(ROOT / "assets" / "realdata_paired.png", dpi=200)
fig.savefig(ROOT / "assets" / "realdata_paired.pdf")
plt.close(fig)

# ---------------------------------------------------------------- numbers quoted in the text
for setting in ("unrestricted", "0.05", "0.10"):
    for kind in KINDS:
        rkk = ranks(kind, setting)
        print(f"== {setting} {kind}")
        for m in LEARNERS + REFKEYS + ["V2", "V4"]:
            mu, se = msd(m, kind, setting)
            extra = "" if m == "DASH" else (lambda p: f"  DASH-: med {p['med']:+.3f} [{p['q1']:+.3f},{p['q3']:+.3f}] "
                                                      f"mean {p['mean']:+.3f} n+ {p['npos']}")(paired("DASH", m, kind, setting))
            r_ = f" rank {rkk[m]:.2f}" if m in LEARNERS else ""
            print(f"  {m:12s} {mu:.3f} (SD {se:.3f}){r_}{extra}")
print("rare", {m: {c: round(v, 3) for c, v in r.items()} for m, r in rare.items()})
print("ref rare", {k: {c: round(v, 3) for c, v in r.items()} for k, r in ref_rare.items()})
print("moved", {m: {c: round(v, 3) for c, v in r.items()} for m, r in moved.items()})
print("fallback", {m: {c: round(v, 3) for c, v in r.items()} for m, r in fallback.items()})
P = np.array([float(r["pearson"]) for r in corr]); Sp = np.array([float(r["spearman"]) for r in corr])
print(f"corr pearson {P.min():+.2f}..{P.max():+.2f}, spearman {Sp.min():+.2f}..{Sp.max():+.2f}, "
      f"slope<0 in {sum(float(r['slope']) < 0 for r in corr)}")
eff = np.array([A[s]["effective_aux_weight"] for s in SEEDS])
print(f"effective aux weight median {np.median(eff):.3f} [{eff.min():.3f}, {eff.max():.3f}]")
print("verified against r26_A and r27 summaries; wrote tables/realdata_{main,ablation,restricted,contrasts}.tex, "
      "assets/realdata_{values,paired}.{pdf,png}")
