#!/usr/bin/env python3
"""Policy networks with a chosen number of hidden layers; the functions are imported by the run scripts."""
import sys

import numpy as np

WINDOW_NUM, DIM, CREW, LOWER, UPPER, SIGMA = 5, 8, 20., 0., 5., 1.
DEPTHS = {0: (), 1: (16,), 2: (16, 16)}


def nn_dose(torch, model):
    def f(j, S, acts=None):
        model.eval()
        with torch.no_grad():
            return model(int(j), torch.tensor(np.asarray(S), dtype=torch.float32)).numpy().astype(float)
    return f


def evaluate(mm, test, Beta, rho, linear, dose_fn):
    """run_simulation's evaluation loop.  Returns value and mean |dose - d*|."""
    per, dev = [], []
    for pid in test:
        s = []
        for j, w in enumerate(test[pid]):
            S, acts = w["state"], w["drug_dosage"]
            T = len(acts)
            d_o = np.clip(np.array([mm.idr(S[k], aux=False, test=True, overlap=rho, linear=linear) for k in range(T)],
                                   dtype=float), LOWER, UPPER)
            a = np.clip(dose_fn(j, S, acts), LOWER, UPPER)
            s.append(sum(mm.get_reward(Beta[j, :], S[k], float(a[k]), float(d_o[k]), SIGMA, LOWER, UPPER, c=CREW,
                                       test=True) for k in range(T)))
            dev.append(np.abs(a[:T] - d_o))
        per.append(np.mean(s))
    return float(np.mean(per)), float(np.mean(np.concatenate(dev)))
