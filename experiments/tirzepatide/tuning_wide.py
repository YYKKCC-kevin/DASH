#!/usr/bin/env python3
"""Candidate grids of DASH-IDR and DWL-IDR; extends tuning.py."""
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tuning as r20  # noqa: E402

rcr, trials, r18, r17, r13, r11, mms = r20.rcr, r20.trials, r20.r18, r20.r17, r20.r13, r20.r11, r20.mms
PHIS = [.2, .3, .45, .6, .9, 1.2, 1.8, 2.4, 3., 3.6, 4.8]
R20_DASH_PHI = 1.2


def candidates(name):
    """Grid order of 16.1: b outer, phi ascending, lambda ascending."""
    if name == "DASH":
        return [dict(phi=p, lam=x, b=b) for b in r20.BOOT for p in PHIS for x in r20.LAMBDAS]
    if name == "DWL":
        return [dict(phi=p, b=b) for b in r20.BOOT for p in PHIS]
    raise KeyError(name)


_set_arm = rcr.set_arm


def fit_candidate(name, c, arm, seed, train, val, test, log):
    """R20's fit_candidate; for DASH, phi_n is written into REWARD_SHAPING_CFG right after set_arm resets it."""
    if name != "DASH":
        return r20.fit_candidate(name, c, arm, seed, train, val, test, log)

    def set_arm_phi(a):
        _set_arm(a)
        trials.REWARD_SHAPING_CFG["phi_n"] = float(c["phi"])

    rcr.set_arm = set_arm_phi
    try:
        return r20.fit_candidate(name, c, arm, seed, train, val, test, log)
    finally:
        rcr.set_arm = _set_arm
        _set_arm(arm)
