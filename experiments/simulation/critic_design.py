#!/usr/bin/env python3
"""Design of the critic ablation: shifted logged doses and an auxiliary reward whose centre is shifted in a region R.

Provides the data patch, the learners DWL-IDR, AUX-IDR and behavior cloning, the evaluation and the cross-validation rule
used by critic_ablation.py.  Conditions: "aligned" (no auxiliary shift) and "b<x>" (shift x in R)."""
import sys

import numpy as np
from scipy.stats import spearmanr

import main_linear
import cv_fitters
import main_nonlinear as o47
import fitters as tl

DELTA_B = 0.7
ALPHAS = (0.0, 1.0, 5.0, 25.0, 100.0, 400.0)
LRQ = (1e-3, 5e-3)
NL_LR = 1e-3


def in_R(X):
    return float(np.asarray(X, float)[4]) > 0.0                      # R = {s_5 > 0}


def patch(mm, delta_b, delta_a):
    """54h: wraps mm.idr and mm.sample_action; returns an undo function."""
    orig_idr, orig_sa = mm.idr, mm.sample_action
    last = {"s": None}

    def idr(X, aux=True, test=False, overlap=1, linear=False, rng=None):
        out = orig_idr(X, aux=aux, test=test, overlap=overlap, linear=linear, rng=rng)
        if not test:
            if not aux:
                last["s"] = np.array(X, dtype=float, copy=True)
            elif delta_a and in_R(X):
                out = out + delta_a
        return out

    def sample_action(d, lower=0, upper=5, rng=None):
        s = last["s"]
        assert s is not None, "sample_action called without a preceding primary idr call"
        last["s"] = None
        return orig_sa(d + (delta_b if in_R(s) else 0.0), lower=lower, upper=upper, rng=rng)

    mm.idr, mm.sample_action = idr, sample_action

    def undo():
        mm.idr, mm.sample_action = orig_idr, orig_sa
    return undo


def mbar(mm, S, linear):
    return np.clip([mm.idr(s, aux=False, test=True, overlap=1.0, linear=linear) for s in S], tl.LOWER, tl.UPPER)


class Ev54(tl.Evaluator):
    """tl.Evaluator plus region-split outputs (54j) and the logged doses of the test steps."""

    def __init__(self, mm, test, Beta, linear):
        super().__init__(mm, test, Beta, 1.0, linear)
        self.A = {}
        for j in self.S:
            As = [np.asarray(test[pid][j]["drug_dosage"], float) for pid in self.pids if len(test[pid]) > j]
            self.A[j] = np.concatenate(As)
            assert len(self.A[j]) == len(self.D[j])

    def full(self, dose_fn):
        mm = self.mm
        tot, nwin = np.zeros(len(self.pids)), np.zeros(len(self.pids))
        rr, ro, fol, dr, do = [], [], [], [], []
        for j in self.S:
            a = np.clip(dose_fn(j, self.S[j]), tl.LOWER, tl.UPPER)
            r = np.array([mm.get_reward(self.Beta[j, :], s, float(ak), float(dk), tl.SIGMA, tl.LOWER, tl.UPPER, c=tl.CREW,
                                        test=True) for s, ak, dk in zip(self.S[j], a, self.D[j])])
            np.add.at(tot, self.idx[j], r)
            nwin[np.unique(self.idx[j])] += 1
            m = self.S[j][:, 4] > 0
            rr.append(r[m]); ro.append(r[~m])
            fol.append((a[m] - self.D[j][m]) / DELTA_B)
            dr.append(np.abs(a[m] - self.D[j][m])); do.append(np.abs(a[~m] - self.D[j][~m]))
        c = np.concatenate
        return dict(V=float(np.mean(tot / nwin)), r_R=float(c(rr).mean()), r_out=float(c(ro).mean()),
                    follow_R=float(c(fol).mean()), mad_R=float(c(dr).mean()), mad_out=float(c(do).mean()),
                    share_R=float(len(c(rr)) / (len(c(rr)) + len(c(ro)))))


def cv_pick(mm, torch, D, seed, cands, make_policy, fit_data):
    """Cross-validation: folds of D['splits'], fitted on fit_data, scored on the primary window sums of D['data']."""
    phi, ids = D["phi_n"], [tl.cid(c) for c in cands]
    folds = []
    for fit_ids, val_ids in D["splits"]:
        F = cv_fitters.AuxFitter(mm, torch, {p: fit_data[p] for p in fit_ids}, phi, seed)
        wp = tl.win_packs(D["data"], val_ids)
        folds.append({i: tl.win_crit(tl.nn_dose(torch, make_policy(F, c)), wp, phi) for c, i in zip(cands, ids)})
    cv, chosen, nf, nu = cv_fitters.choose(folds, ids)
    return cands[ids.index(chosen)], dict(chosen=chosen, cv=cv, none_finite=nf, n_undefined=nu)


def critic_diag(mm, F, c, rng_depth, linear):
    """54j: in R training steps, Spearman of the critic term (-adv) and of reward2 with -|A - m̄(X)|."""
    pre = F.critic(c["lr_q"], rng_depth)
    adv, r2, close = [], [], []
    for p in pre:
        if p is None:
            continue
        X, A, R2, _, a = (t.detach().cpu().numpy() for t in p)
        m = X[:, 4] > 0
        adv.append(-a[m]); r2.append(R2[m])
        close.append(-np.abs(A[m] - mbar(mm, X[m], linear)))
    adv, r2, close = (np.concatenate(v) for v in (adv, r2, close))
    return dict(critic_term=float(spearmanr(adv, close)[0]), reward2=float(spearmanr(r2, close)[0]), n=int(len(close)))


def train_steps(D):
    X = np.vstack([np.asarray(e["state"], float)[:len(e["drug_dosage"])] for p in D["tr"] for e in D["data"][p]])
    A = np.concatenate([np.asarray(e["drug_dosage"], float) for p in D["tr"] for e in D["data"][p]])
    return X, A
