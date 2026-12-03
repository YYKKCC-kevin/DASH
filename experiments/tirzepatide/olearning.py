#!/usr/bin/env python3
"""L-O and K-O (Chen, Zeng and Kosorok, 2016) for the tirzepatide data; the window reward is split equally over its steps."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fqe as r18  # noqa: E402

r17, r13, r11, rcr = r18.r17, r18.r13, r18.r11, r18.rcr
PHIS = [.4, .35, .3, .25, .2, .15, .1, .05]
CS = [.1, 1., 10., 100., 1000.]
GAMMA_C = [.5, 1., 2.]
EPS, MAXIT, TOL, SVR_MAXITER = .1, 100, 1e-8, 1_000_000
NFOLD = 5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ data ---------------------------------------------
def steps(d):
    """Learner-format dict -> step rows: X (state), code, R_step = value_diff / T, patient id."""
    X, A, R, P = [], [], [], []
    for pid, ws in d.items():
        for w in ws:
            a = np.asarray(w["drug_dosage"], float).ravel()
            S = np.asarray(w["state"], float)[:len(a)]
            X.append(S)
            A.append(a)
            R.append(np.full(len(a), float(w["value_diff"]) / len(a)))
            P += [pid] * len(a)
    return np.vstack(X), np.rint(np.concatenate(A)).astype(int), np.concatenate(R), np.array(P)


class Prop:
    """Section 5: log(dose in mg) ~ N(m(X), sigma^2), m by SVR (sklearn defaults), sigma from in-sample residuals."""

    def __init__(self, X, code):
        y = np.log(2.5 * (code + 1))
        self.m = SVR().fit(X, y)
        self.s = float(np.sqrt(np.mean((y - self.m.predict(X)) ** 2)))

    def p(self, X, code):
        mg = 2.5 * (code + 1)
        z = (np.log(mg) - self.m.predict(X)) / self.s
        return np.exp(-.5 * z * z) / (np.sqrt(2 * np.pi) * self.s * mg)


# ------------------------------------------------------------------ O-learning ---------------------------------------
def dc_fit(X, A01, u, Rs, phi, C, kernel, gamma):
    """DC algorithm of sections 3.1-3.2: LS start on the upper-50% reward rows, then weighted epsilon-0 SVR on the
    active set {|A - f| <= phi} until the active set repeats or the fit moves < 1e-8."""
    top = Rs >= np.median(Rs)
    model = LinearRegression().fit(X[top], A01[top])
    f = model.predict(X)
    prev, it = None, 0
    for it in range(1, MAXIT + 1):
        act = np.abs(A01 - f) <= phi
        if not act.any() or (prev is not None and np.array_equal(act, prev)):
            break
        kw = dict(gamma=gamma) if kernel == "rbf" else {}
        svr = SVR(kernel=kernel, epsilon=0., C=C, max_iter=SVR_MAXITER, **kw).fit(X[act], A01[act], sample_weight=u[act])
        fn = svr.predict(X)
        model, moved = svr, float(np.max(np.abs(fn - f)))
        f, prev = fn, act
        if moved < TOL:
            break
    return model, it


def veps(f, A01, Rs, p):
    """Section 3.3 criterion with eps = .1 on the [0, 1] dose scale."""
    return float(np.mean(Rs * (np.abs(A01 - f) < EPS) / (2 * EPS * p)))


def olearn(kernel, Xtr, Ctr, Rtr, Ptr, prop, Xva, Cva, Rva):
    """prop=None: the paper's unadjusted variant (p(A|X) constant, )."""
    A01, Ava = Ctr / 5., Cva / 5.
    if prop is None:
        ptr, pva = np.ones(len(Xtr)), np.ones(len(Xva))
    else:
        ptr, pva = prop.p(Xtr, Ctr), prop.p(Xva, Cva)
    u = Rtr / ptr
    u = u / u.mean()
    perm = np.random.default_rng(0).permutation(np.unique(Ptr))
    fold = {p: i % NFOLD for i, p in enumerate(perm)}
    fid = np.array([fold[p] for p in Ptr])
    if kernel == "rbf":
        sub = Xtr if len(Xtr) <= 2000 else Xtr[np.random.default_rng(0).choice(len(Xtr), 2000, replace=False)]
        med2 = float(np.median(pdist(sub, "sqeuclidean")))   # same pairs as the upper triangle; O(n^2) not O(n^2 p) memory
        gammas = [1. / (c * med2) for c in GAMMA_C]
    else:
        gammas = [None]
    log, best = [], None
    for phi in PHIS:
        cv = []
        for C in CS:
            for gi, g in enumerate(gammas):
                sc = []
                for k in range(NFOLD):
                    tr, te = fid != k, fid == k
                    m, _ = dc_fit(Xtr[tr], A01[tr], u[tr], Rtr[tr], phi, C, kernel, g)
                    sc.append(veps(m.predict(Xtr[te]), A01[te], Rtr[te], ptr[te]))
                cv.append((float(np.mean(sc)), C, gi))
        cvbest = max(cv, key=lambda z: z[0])           # first maximum in grid order
        model, nit = dc_fit(Xtr, A01, u, Rtr, phi, cvbest[1], kernel, gammas[cvbest[2]])
        vs = veps(model.predict(Xva), Ava, Rva, pva)
        log.append(dict(phi=phi, C=cvbest[1], gamma_c=GAMMA_C[cvbest[2]] if kernel == "rbf" else None,
                        cv=cvbest[0], val=vs, dc_iter=nit))
        if best is None or vs > best[0]:
            best = (vs, phi, model, len(log) - 1)
    return best[2], dict(selected=log[best[3]], grid=log, weight_max_over_mean=float(u.max()),
                         prop_sigma=None if prop is None else prop.s)


def predict(model, d):
    return {pid: [5. * np.clip(model.predict(np.asarray(w["state"], float)[:len(np.asarray(w["drug_dosage"]).ravel())]),
                               0., 1.) for w in ws] for pid, ws in d.items()}


# ------------------------------------------------------------------ one split ----------------------------------------
VARIANTS = {"LO": "linear", "KO": "rbf", "LOn": "linear", "KOn": "rbf"}
