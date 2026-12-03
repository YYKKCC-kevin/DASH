#!/usr/bin/env python3
"""Training-set correlation between the window-mean BMI reward and the window HbA1c reward, per partition.

python bmi_hba1c_correlation.py      -> results_main/diag_corr_F.csv"""
import csv
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr

import run as w
import protocol_state22 as r17

path, digest = w.data_sources()["r29"]
assert w.sha(path) == digest, path
r17.DATA17, r17.DATA17_SHA = path, digest

import main_runs as r26  # noqa: E402
import protocol_shared_reward as r11  # noqa: E402

r11.install()
r17.install17()
r26.install26()
assert r17.r13.SOURCES["INT"] == (path, digest), r17.r13.SOURCES["INT"]
cohorts, _ = r26.build_cohorts()
F = cohorts["F"]
r26.MASK.clear()
r26.MASK.update(r26.obs_mask(F))
rows = []
for seed in range(40, 70):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sp = r26.prepare(F, "fair", seed)
    xs, ys = [], []
    for pid, windows in sp["train"].items():
        for j, win in enumerate(windows):
            r2 = np.asarray(win.get("reward2", []), dtype=float)
            r2 = r2[r26.mask_for(pid, j, len(r2)) & np.isfinite(r2)]
            if r2.size:
                xs.append(float(np.mean(r2)))
                ys.append(float(sp["EVAL"]["train"][pid][j]["value_diff"]))
    x, y = np.asarray(xs), np.asarray(ys)
    cal = r26.fit_calibrator_masked(sp["train"])
    rows.append(dict(seed=seed, n_windows=len(x), pearson=pearsonr(x, y)[0], pearson_p=pearsonr(x, y)[1],
                     spearman=spearmanr(x, y)[0], slope=cal["coef"]))
    print(rows[-1], flush=True)
out = r26.HERE / "results_main" / "diag_corr_F.csv"
assert not out.exists(), out
with open(out, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
P = np.array([r["pearson"] for r in rows]); S = np.array([r["spearman"] for r in rows]); B = np.array([r["slope"] for r in rows])
print(f"pearson {P.min():+.2f} to {P.max():+.2f} (p<.05 in {sum(r['pearson_p'] < .05 for r in rows)}/30); "
      f"spearman {S.min():+.2f} to {S.max():+.2f} (positive {int((S > 0).sum())}/30); slope negative {int((B < 0).sum())}/30")
