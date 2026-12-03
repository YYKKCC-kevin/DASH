#!/usr/bin/env python3
"""Choice of alpha_sh in {0, 1, 5, 25, 100, 400} by cross-validation; the functions are imported by main_linear.py."""
import copy
import sys

import numpy as np

import aux_design
import policy_depth as dp
import cv_fitters
import main_nonlinear as o47
import fitters as tl

ALPHAS = (0.0, 1.0, 5.0, 25.0, 100.0, 400.0)
LR = 5e-3


def raw_fields(D):
    """state, drug_dosage, reward of every window, for C48a."""
    return {p: [(np.asarray(e["state"]), np.asarray(e["drug_dosage"]), np.asarray(e["reward"])) for e in wins]
            for p, wins in D["data"].items()}


def same_fields(a, b):
    if a.keys() != b.keys():
        return False
    for p in a:
        if len(a[p]) != len(b[p]):
            return False
        for x, y in zip(a[p], b[p]):
            if not all(np.array_equal(u, v) for u, v in zip(x, y)):
                return False
    return True
