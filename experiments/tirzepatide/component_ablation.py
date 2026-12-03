#!/usr/bin/env python3
"""Variants of the matched component ablation.

V1 window term alone (DWL-IDR), V2 window term plus standardized BMI term, V3 DASH-IDR (HbA1c-trained critic),
V4 critic and reward model trained on window sums of the BMI reward.  All share one tuning budget."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tuning_wide as r22  # noqa: E402

rcr, r18, r17, r13, r11, mms, r20, trials = r22.rcr, r22.r18, r22.r17, r22.r13, r22.r11, r22.mms, r22.r20, r22.trials
PHIS = [.05, .1, .15, .2, .3, .45, .6, .9, 1.2, 1.8, 2.4, 3., 3.6, 4.8]
SCALES = r20.LAMBDAS                       # 1, 2, ..., 128
VARIANTS = ("V1", "V2", "V4")
RARE = (.05, .10)
LAMBDA_WIN = .2                            # weight of the window term in REWARD_SHAPING_CFG


def candidates():
    """19.3 grid order: b outer, phi ascending, scale ascending."""
    return [dict(phi=p, s=x, b=b) for b in r20.BOOT for p in PHIS for x in SCALES]


# ---------------------------------------------------------------- V4: reward net fitted to the BMI window sums -------
_shared_rnet = r11.train_reward_model_shared
V4_TARGET_GAP = [0.]                       # max |sum reward2 - value_diff| seen by the patched reward net (C9)


def train_reward_model_auxtarget(data, *args, **kw):
    d2 = {}
    for pid, ws in data.items():
        d2[pid] = []
        for w in ws:
            r2 = np.asarray(w["reward2"], dtype=float)
            assert np.isfinite(r2).all() and len(r2) == len(w["drug_dosage"])
            V4_TARGET_GAP[0] = max(V4_TARGET_GAP[0], abs(float(r2.sum()) - float(np.asarray(w["value_diff"]))))
            d2[pid].append(dict(w, value_diff=float(r2.sum())))
    return _shared_rnet(d2, *args, **kw)


def fit_variant(name, c, arm, seed, train, val, test, log):
    """r20.fit_candidate('DASH', ...) with the 19.2 switches applied after set_arm; DASH itself for name 'DASH'."""
    lam = 0. if name == "V1" else float(c["s"])
    extra = {"phi_n": float(c["phi"])}
    if name == "V1":
        extra["lambda_win"] = LAMBDA_WIN * float(c["s"])
    elif name == "V2":
        extra["alpha_sh"] = extra["alpha_aux_shape"] = 0.
    _set = r22._set_arm

    def set_arm_variant(a):
        _set(a)
        assert trials.REWARD_SHAPING_CFG["lambda_win"] == LAMBDA_WIN
        trials.REWARD_SHAPING_CFG.update(extra)

    rcr.set_arm = set_arm_variant
    if name == "V4":
        r11.mm.train_reward_model = train_reward_model_auxtarget
    try:
        return r20.fit_candidate("DASH", dict(lam=lam, b=c["b"]), arm, seed, train, val, test, log)
    finally:
        rcr.set_arm = _set
        r11.mm.train_reward_model = _shared_rnet
        _set(arm)
