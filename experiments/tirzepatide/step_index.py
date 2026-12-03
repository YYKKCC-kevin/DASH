#!/usr/bin/env python3
"""Per-step arrays of the analysis data in stored order (patients, windows, steps)."""
import numpy as np

HR, SBP, DBP = 12, 13, 14


def steps(raw):
    """Per-step arrays in dict_all order (patients, windows, steps)."""
    rows = [(pi, j, k, len(w["drug_dosage"])) for pi, (p, ws) in enumerate(raw.items())
            for j, w in enumerate(ws) for k in range(len(w["drug_dosage"]))]
    S = np.concatenate([np.asarray(w["state"], float) for ws in raw.values() for w in ws])
    code = np.concatenate([np.asarray(w["drug_dosage"], float) for ws in raw.values() for w in ws])
    a0 = np.concatenate([np.asarray(w["reward_bmi"], float) for ws in raw.values() for w in ws])
    pid = np.array([r[0] for r in rows])
    vit_ok = np.isfinite(S[:, [HR, SBP, DBP]]).all(1)
    okp = {p: vit_ok[pid == p].all() for p in np.unique(pid)}
    F = np.array([okp[p] for p in pid])
    return dict(rows=rows, S=S, code=code, a0=a0, pid=pid, k=np.array([r[2] for r in rows]),
                n=np.array([r[3] for r in rows]), F=F)
