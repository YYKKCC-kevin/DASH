#!/usr/bin/env python3
"""Linear and kernel O-learning (L-O and K-O; Chen, Zeng and Kosorok, 2016) in the simulation.

The window reward is split equally over the steps of the window.  The paper uses --prop const: no propensity adjustment.

python olearning.py --src ../../src/simulation --setting Linear --N 100 --seeds 0 1 --prop const --methods LO --out runs/olearning/LO
  -> <out>/<setting>_N<N>_s<seed>.json"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR

PHI = .1
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.]          # lambda_n; C = 1 / (n * phi * lambda_n)
GAMMA_C = [.5, 1., 2.]
EPS, MAXIT, TOL, SVR_MAXITER, NFOLD = .01, 100, 1e-8, 1_000_000, 5
TOL_RBF = 1e-3                                # K-O DC move tolerance = libsvm tol
MAXIT_RBF, CV_SUBJ_RBF = 10, 400              # K-O DC cap; CV on at most 400 training subjects
WINDOW_NUM, DIM, CREW, LOWER, UPPER, SIGMA = 5, 8, 20., 0., 5., 1.
HIT = {"n": 0}          # SVR fits that stopped at max_iter (C2)


# ------------------------------------------------------------------ data (run_simulation, copied) --------------------
def make_data(mm, N, seed, linear):
    np.random.seed(seed)
    mm.set_global_seed(seed, deterministic=False)
    Beta = np.zeros((WINDOW_NUM, DIM))
    Beta2 = np.zeros((WINDOW_NUM, DIM))
    Beta[:, 0:5] = np.random.uniform(-1, 1, (WINDOW_NUM, 5))
    Beta2[:, 0:5] = np.random.uniform(-1, 1, (WINDOW_NUM, 5))
    data, Beta, Beta2, _ = mm.get_data(N, DIM, seed, Beta, Beta2, window_num=WINDOW_NUM, c=CREW, overlap=1.0,
                                       setting="hete", linear=linear)
    ids = list(data.keys())
    tr, te = train_test_split(ids, test_size=.2, random_state=seed)
    return {p: data[p] for p in tr}, {p: data[p] for p in te}, Beta


def steps(d):
    """X = state, A = dose, R = window reward / number of steps, P = subject id."""
    X, A, R, P = [], [], [], []
    for pid, ws in d.items():
        for w in ws:
            a = np.asarray(w["drug_dosage"], float).ravel()
            X.append(np.asarray(w["state"], float)[:len(a)])
            A.append(a)
            R.append(np.full(len(a), float(w["value_diff"]) / len(a)))
            P += [pid] * len(a)
    return np.vstack(X), np.concatenate(A), np.concatenate(R), np.array(P)


def steps_window(d):
    """window index of every row, in the same order as steps()."""
    J = []
    for pid, ws in d.items():
        for j, w in enumerate(ws):
            J += [j] * len(np.asarray(w["drug_dosage"], float).ravel())
    return np.array(J)


def init_net(mm):
    """run_simulation's base_policy_init (policy_init_seed 0; 5 windows, 8 inputs, hidden (16, 16), dmax 5, sigmoid)."""
    import torch
    mm.set_global_seed(0, deterministic=False)
    net = mm.WindowedDoseNet(WINDOW_NUM, DIM, hidden=(16, 16), dmax=UPPER, link="sigmoid").to("cpu").eval()
    def dose(j, S):
        with torch.no_grad():
            return net(int(j), torch.tensor(np.asarray(S, float), dtype=torch.float32)).numpy().astype(float)
    return dose


def value_j(mm, test, Beta, linear, rule_j):
    """value() with the window index passed to the rule: rule_j(j, states) -> doses."""
    per = []
    for pid in test:
        s = []
        for j, w in enumerate(test[pid]):
            S, acts = w["state"], w["drug_dosage"]
            T = len(acts)
            d_o = np.clip(np.array([mm.idr(S[k], aux=False, test=True, overlap=1.0, linear=linear) for k in range(T)],
                                   dtype=float), LOWER, UPPER)
            a = np.clip(rule_j(j, np.asarray(S, float)[:T]), LOWER, UPPER)
            s.append(sum(mm.get_reward(Beta[j, :], S[k], float(a[k]), float(d_o[k]), SIGMA, LOWER, UPPER, c=CREW,
                                       test=True) for k in range(T)))
        per.append(np.mean(s))
    return float(np.mean(per))


def value(mm, test, Beta, linear, rule):
    """run_simulation's evaluation loop; rule(states, actions, d_opts) -> doses."""
    per = []
    for pid in test:
        s = []
        for j, w in enumerate(test[pid]):
            S, acts = w["state"], w["drug_dosage"]
            T = len(acts)
            d_o = np.clip(np.array([mm.idr(S[k], aux=False, test=True, overlap=1.0, linear=linear) for k in range(T)],
                                   dtype=float), LOWER, UPPER)
            a = rule(S, acts, d_o)
            s.append(sum(mm.get_reward(Beta[j, :], S[k], float(a[k]), float(d_o[k]), SIGMA, LOWER, UPPER, c=CREW,
                                       test=True) for k in range(T)))
        per.append(np.mean(s))
    return float(np.mean(per))


# ------------------------------------------------------------------ O-learning (Chen et al. 2016) --------------------
class Prop:
    """known behaviour density.  c = clip(m(X) + U, 0, 5), U ~ Unif(-.3, .3); A | c ~ .8 Unif[c -+ 1] + .2 Unif[c -+ 1.5]
    (both truncated to [0, 5]); p(a|X) = average over U on a 601-point grid."""
    UG = np.linspace(-.3, .3, 601)

    def __init__(self, mm, linear):
        self.mm, self.linear, self.s = mm, linear, None

    def p(self, X, A):
        m = np.array([self.mm.idr(x, aux=False, test=True, overlap=1.0, linear=self.linear) for x in X], float)
        out = np.empty(len(X))
        for i in range(0, len(X), 4000):
            c = np.clip(m[i:i + 4000, None] + self.UG[None, :], LOWER, UPPER)
            a = A[i:i + 4000, None]
            dens = 0.
            for w, h in ((.8, 1.), (.2, 1.5)):
                lo, hi = np.maximum(LOWER, c - h), np.minimum(UPPER, c + h)
                dens = dens + w * ((a >= lo) & (a <= hi)) / (hi - lo)
            out[i:i + 4000] = dens.mean(1)
        self.floor_hits = getattr(self, "floor_hits", 0) + int((out < 1e-6).sum())
        return np.maximum(out, 1e-6)


class EstProp:
    """estimated behaviour density from the training rows (X, A) only; no d*.
    A | X ~ N(m(X), s^2) truncated to [0, 5]; m by HistGradientBoostingRegressor, cross-fitted over 5 subject folds;
    s = sd of out-of-fold residuals; density floored at its 1st percentile over the training rows."""

    def __init__(self, X, A, P):
        perm = np.random.default_rng(0).permutation(np.unique(P))
        fold = {p: i % NFOLD for i, p in enumerate(perm)}
        fid = np.array([fold[p] for p in P])
        m = np.empty(len(X))
        for k in range(NFOLD):
            fit = HistGradientBoostingRegressor(random_state=0).fit(X[fid != k], A[fid != k])
            m[fid == k] = fit.predict(X[fid == k])
        s = float(np.std(A - m))
        z = norm.cdf((UPPER - m) / s) - norm.cdf((LOWER - m) / s)
        dens = norm.pdf((A - m) / s) / (s * np.maximum(z, 1e-12))
        floor = float(np.quantile(dens, .01))
        self.X, self.A = X, A
        self.dens = np.maximum(dens, floor)
        self.diag = dict(kind="est", s_hat=s, floor=floor, floor_share=float(np.mean(dens < floor)),
                         m_resid_mean=float(np.mean(A - m)))

    def p(self, X, A):
        assert X is self.X and A is self.A, "EstProp is fitted on, and only evaluated at, the training rows"
        return self.dens


class ConstProp:
    """no propensity adjustment (Chen et al. 2016, sec. 6.2 variant): p(a|X) = 1/5 for every row."""

    def __init__(self):
        self.diag = dict(kind="const", p=1. / UPPER)

    def p(self, X, A):
        return np.full(len(X), 1. / UPPER)


class Lin:
    def __init__(self, th):
        self.th = th

    def predict(self, X):
        return X @ self.th[:-1] + self.th[-1]


def irls(X, y, u, C, th=None, delta=1e-7, maxit=1000, tol=1e-10):
    """exact argmin_{w,b} .5||w||^2 + C sum u_i |y_i - w'x_i - b| (b unpenalised) by IRLS / MM."""
    n, p = X.shape
    Z = np.hstack([X, np.ones((n, 1))])
    pen = np.eye(p + 1)
    pen[p, p] = 0.
    if th is None:
        th = np.linalg.solve(Z.T @ (Z * u[:, None]) + 1e-8 * np.eye(p + 1), Z.T @ (u * y))

    def obj(t):
        return .5 * t[:p] @ t[:p] + C * np.sum(u * np.abs(y - Z @ t))
    o = obj(th)
    for _ in range(maxit):
        v = C * u / np.maximum(np.abs(y - Z @ th), delta)
        th = np.linalg.solve(Z.T @ (Z * v[:, None]) + pen, Z.T @ (v * y))
        on = obj(th)
        if o - on <= tol * max(1., abs(o)):
            break
        o = on
    return th


def svr_fit(X, y, w, C, gamma):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        m = SVR(kernel="rbf", gamma=gamma, epsilon=0., C=C, max_iter=SVR_MAXITER, cache_size=2000).fit(X, y, sample_weight=w)
    HIT["n"] += sum(issubclass(r.category, ConvergenceWarning) for r in rec)
    return m


def dc_fit(X, A01, u, Rs, phi, lam, kernel, gamma, f0=None):
    """DC algorithm with C = 1 / (n phi lambda); linear subproblems by IRLS (warm start), rbf by libsvm.
    f0: starting rule on the [0, 1] scale at these rows; None = Chen's LS start."""
    C = 1. / (len(X) * phi * lam)
    if f0 is None:
        top = Rs >= np.median(Rs)
        model = LinearRegression().fit(X[top], A01[top])
        f = model.predict(X)
    else:
        model, f = None, np.asarray(f0, float).copy()
    prev, it, th = None, 0, None
    for it in range(1, (MAXIT if kernel == "linear" else MAXIT_RBF) + 1):
        act = np.abs(A01 - f) <= phi
        if not act.any() or (prev is not None and np.array_equal(act, prev)):
            break
        if kernel == "linear":
            th = irls(X[act], A01[act], u[act], C, th)
            new = Lin(th)
        else:
            new = svr_fit(X[act], A01[act], u[act], C, gamma)
        fn = new.predict(X)
        model, moved = new, float(np.max(np.abs(fn - f)))
        f, prev = fn, act
        if moved < (TOL if kernel == "linear" else TOL_RBF):
            break
    assert model is not None, "no DC step taken from the random start"
    return model, it


def veps(f, A01, Rs, p01):
    return float(np.mean(Rs * (np.abs(A01 - f) < EPS) / (2 * EPS * p01)))


def gammas_for(kernel, X):
    if kernel != "rbf":
        return [None]
    sub = X if len(X) <= 2000 else X[np.random.default_rng(0).choice(len(X), 2000, replace=False)]
    med2 = float(np.median(pdist(sub, "sqeuclidean")))
    return [1. / (c * med2) for c in GAMMA_C]


def olearn(kernel, X, A, R, P, prop, f0=None):
    A01 = A / UPPER
    Rs = R - R.min()
    p01 = UPPER * prop.p(X, A)                        # density of A/5
    u = Rs / p01
    u = u / u.mean()
    perm = np.random.default_rng(0).permutation(np.unique(P))
    if kernel == "rbf":
        perm = perm[:CV_SUBJ_RBF]                     # CV on at most 400 training subjects
    fold = {p: i % NFOLD for i, p in enumerate(perm)}
    fid = np.array([fold.get(p, -1) for p in P])
    gam = gammas_for(kernel, X)
    cv = []
    for lam in LAMS:
        for gi, g in enumerate(gam):
            sc = []
            for k in range(NFOLD):
                tr, te = (fid != k) & (fid >= 0), fid == k
                m, _ = dc_fit(X[tr], A01[tr], u[tr], Rs[tr], PHI, lam, kernel, g, None if f0 is None else f0[tr])
                sc.append(veps(m.predict(X[te]), A01[te], Rs[te], p01[te]))
            cv.append((float(np.mean(sc)), lam, gi))
    best = max(cv, key=lambda z: z[0])                # first maximum in grid order
    model, nit = dc_fit(X, A01, u, Rs, PHI, best[1], kernel, gam[best[2]], f0)
    return model, dict(lam=best[1], gamma_c=GAMMA_C[best[2]] if kernel == "rbf" else None, cv=best[0], dc_iter=nit,
                       cv_grid=[list(z) for z in cv], w_max_over_mean=float(u.max()), cv_subjects=int(len(perm)),
                       w_ess_share=float(u.sum() ** 2 / (u ** 2).sum() / len(u)))


# ------------------------------------------------------------------ driver -------------------------------------------
def run_one(mm, setting, N, seed, methods, prop_kind="known", start="ls"):
    tic = time.time()
    linear = setting == "Linear"
    train, test, Beta = make_data(mm, N, seed, linear)
    X, A, R, P = steps(train)
    out = dict(setting=setting, N=N, seed=seed, n_train_rows=len(X),
               obr=value(mm, test, Beta, linear, lambda S, acts, d_o: np.asarray(acts, float)),
               bestr=value(mm, test, Beta, linear, lambda S, acts, d_o: d_o), learners={})
    t0 = time.time()
    if prop_kind == "const":
        prop = ConstProp()
        out["prop"] = dict(prop.diag, seconds=0.)
    elif prop_kind == "est":
        prop = EstProp(X, A, P)
        out["prop"] = dict(prop.diag, seconds=time.time() - t0)
    else:
        prop = Prop(mm, linear)
        prop.p(X, A)
        out["prop"] = dict(kind="known", floor_hits=prop.floor_hits, seconds=time.time() - t0)
    f0 = None
    out["start"] = start
    if start == "random":
        dose = init_net(mm)
        J = steps_window(train)
        f0 = np.empty(len(X))
        for j in np.unique(J):
            f0[J == j] = dose(j, X[J == j]) / UPPER
        out["start_V"] = value_j(mm, test, Beta, linear, dose)   # C4: value of the starting rule itself
        out["start_mad_train"] = float(np.mean(np.abs(UPPER * f0 - np.clip(
            [mm.idr(x, aux=False, test=True, overlap=1.0, linear=linear) for x in X], LOWER, UPPER))))
    for name in methods:
        t0, HIT["n"] = time.time(), 0
        model, info = olearn({"LO": "linear", "KO": "rbf"}[name], X, A, R, P, prop, f0)
        rule = lambda S, acts, d_o: UPPER * np.clip(model.predict(np.asarray(S, float)), 0., 1.)  # noqa: E731
        dev = [np.abs(rule(w["state"], None, None) - np.clip(
            [mm.idr(s, aux=False, test=True, overlap=1.0, linear=linear) for s in w["state"]], LOWER, UPPER))
            for ws in test.values() for w in ws]
        info.update(V=value(mm, test, Beta, linear, rule), mad_opt=float(np.mean(np.concatenate(dev))),
                    svr_maxiter_hits=HIT["n"], seconds=time.time() - t0)
        out["learners"][name] = info
    out["seconds"] = time.time() - tic
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out", default="out")
    ap.add_argument("--methods", nargs="+", default=["LO", "KO"])
    ap.add_argument("--prop", choices=["known", "est", "const"], default="known")
    ap.add_argument("--start", choices=["ls", "random"], default="ls")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import modeling_methods as mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(a.src) / "modeling_methods.py"]}
    for seed in a.seeds:
        dest = out / f"{a.setting}_N{a.N}_s{seed}.json"
        if dest.exists():
            continue
        r = run_one(mm, a.setting, a.N, seed, a.methods, a.prop, a.start)
        r.update(code=code)
        dest.write_text(json.dumps(r, indent=1, default=float))
        print(f"{a.setting} N={a.N} seed={seed} " + " ".join(
            f"{m} lam={v['lam']:g} g={v['gamma_c']} it={v['dc_iter']} hits={v['svr_maxiter_hits']} {v['seconds']:.0f}s"
            for m, v in r["learners"].items()) + f" | {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
