#!/usr/bin/env python3
"""Grid-SOWL, Grid-SAL and Broadcast-Q in the simulation, tuned by cross-validation on the window criterion.

python comparators.py --src ../../src/simulation --setting Linear --N 100 --seeds 0 --out runs/comparators
  -> <out>/<setting>_N<N>_s<seed>.json
These learners read no auxiliary reward, so one run per (setting, N, seed) serves every overlap level rho."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import main_nonlinear as o47
import fitters as tl

TAUS = (1.0, .25, .5, 2.0, 4.0)                    # listed order = tie order; the stored default first
KAPPAS = (0.0, -2.0, -1.0, 1.0, 2.0)
LAMS = (.05, 0.0, .01, .2, 1.0, 5.0, 25.0, 100.0)
GRID_KW = dict(grid_step=.5, hidden=(32, 32), lr=1e-3, weight_decay=1e-4, epochs=200, batch_size=None, device="cpu",
               patience=20, max_grad_norm=5.0, verbose=False)    # run_simulation defaults
W = tl.WINDOW_NUM


def make_pack(mm, kappa):
    """Copy of mm._pack_shared_grid_classifier_rows; only the grid_sal row weight changes."""
    def pack(data, window_num, grid_values, *, baseline_kind, tau_R=1.0):
        weight_map, weight_params = mm._fit_grid_window_weight_map(data, window_num, tau_R=tau_R)
        X_rows, y_rows, w_rows = [], [], []
        for pid, windows in data.items():
            for j, win in enumerate(windows[:window_num]):
                states = np.asarray(win["state"], dtype=float)
                actions = np.asarray(win["drug_dosage"], dtype=float)
                T = min(states.shape[0], len(actions))
                if T <= 0:
                    continue
                w_ij = weight_map[(pid, j)]
                grid_idx = mm.action_to_grid_index(actions[:T], grid_values).reshape(-1)
                e = np.exp(kappa * np.arange(T) / float(T))
                alpha = e / e.sum()
                for t in range(T):
                    x = mm.append_window_step_features(states[t], j, t, window_num, T)
                    if baseline_kind == "grid_sowl":
                        row_weight = w_ij / float(T)
                    elif baseline_kind == "grid_sal":
                        row_weight = w_ij * float(alpha[t])
                    else:
                        raise ValueError(baseline_kind)
                    X_rows.append(x)
                    y_rows.append(int(grid_idx[t]))
                    w_rows.append(float(row_weight))
        return (np.vstack(X_rows).astype(np.float32), np.asarray(y_rows, dtype=np.int64),
                np.asarray(w_rows, dtype=np.float32), weight_params)
    return pack


def fit_grid(mm, sub, seed, kind, tau, kappa=0.0):
    mm._pack_shared_grid_classifier_rows = make_pack(mm, kappa)
    mm.set_global_seed(seed, deterministic=False)
    if kind == "SOWL":
        model, grid, _ = mm.train_grid_sowl_full_trajectory(sub, window_num=W, tau_R=tau, **GRID_KW)
    else:
        model, grid, _ = mm.train_grid_sal(sub, window_num=W, tau_R=tau, **GRID_KW)
    return lambda d: mm.predict_grid_policy(d, model, grid, window_num=W, device="cpu")


def bq_fit(mm, sub, seed):
    q, beh, grid, _ = mm.train_broadcast_q_regression(sub, window_num=W, q_grid_step=.25, gamma_q=0.0,
                                                      lambda_support=.05, regressor_type="gbrt", seed=seed)
    return q, beh, np.asarray(grid, float)


def bq_predict(mm, fit, d, lams):
    """Vectorized mm.predict_broadcast_q_regression for several lambda_support at once -> {lam: preds}."""
    q, beh, grid = fit
    H, where = [], []
    for pid, windows in d.items():
        for j, win in enumerate(windows[:W]):
            S = np.asarray(win["state"], dtype=float)
            T = int(S.shape[0])
            where.append((pid, len(H), T))
            H += [mm.append_window_step_features(S[t], j, t, W, T) for t in range(T)]
    H = np.vstack(H)
    m = np.asarray(beh.predict(H), dtype=float)
    qv = np.asarray(q.predict(mm.make_broadcast_q_features(np.repeat(H, len(grid), axis=0), np.tile(grid, len(H)))),
                    dtype=float).reshape(len(H), len(grid))
    out = {}
    for lam in lams:
        a = grid[np.argmax(qv - float(lam) * (grid[None, :] - m[:, None]) ** 2, axis=1)]
        p = {pid: [] for pid in d}
        for pid, s, T in where:
            p[pid].append(a[s:s + T].astype(float))
        out[lam] = p
    return out


def win_score(preds, d, phi):
    """window score with step-specific doses: sum_ij w_ij R_ij / sum_ij w_ij,
    w_ij = T_ij^-1 sum_t K_phi(A_ijt - d_ijt), Bartlett."""
    num = den = 0.0
    for pid, windows in d.items():
        for j, e in enumerate(windows[:W]):
            a = np.asarray(e["drug_dosage"], float)
            T = len(a)
            mu = np.clip(np.asarray(preds[pid][j], float)[:T], tl.LOWER, tl.UPPER)
            k = np.clip(1.0 - np.abs(a - mu) / phi, 0.0, None) / phi
            w = float(k.sum()) / T
            num += w * float(e["value_diff"]); den += w
    return num / den if den > 0 else float("nan")


class PredEval:
    """The paper's evaluator (tl.Evaluator / run_simulation reward loop) for per-step predictions."""

    def __init__(self, mm, test, Beta, linear):
        self.mm, self.test, self.Beta = mm, test, Beta
        self.D = {pid: [np.clip([mm.idr(w["state"][k], aux=False, test=True, overlap=1.0, linear=linear)
                                 for k in range(len(w["drug_dosage"]))], tl.LOWER, tl.UPPER) for w in test[pid]]
                  for pid in test}

    def __call__(self, preds):
        mm, per, dev = self.mm, [], []
        for pid, windows in self.test.items():
            s = []
            for j, w in enumerate(windows):
                T = len(w["drug_dosage"])
                a = np.clip(np.asarray(preds[pid][j], float)[:T], tl.LOWER, tl.UPPER)
                d = self.D[pid][j]
                s.append(sum(mm.get_reward(self.Beta[j, :], w["state"][k], float(a[k]), float(d[k]), tl.SIGMA, tl.LOWER,
                                           tl.UPPER, c=tl.CREW, test=True) for k in range(T)))
                dev.append(np.abs(a - d))
            per.append(np.mean(s))
        return float(np.mean(per)), float(np.mean(np.concatenate(dev)))


def choose(folds, ids):
    cv = {i: float(np.mean([f[i] for f in folds])) for i in ids}
    chosen, none_finite = tl.pick(cv, ids)
    return cv, chosen, none_finite


def run(mm, setting, N, seed, check_bq=False):
    D = o47.setup(mm, setting, N, seed, 1.0)                                   # C47a assert = C50c
    data, phi = D["data"], D["phi_n"]
    sub = lambda ids: {p: data[p] for p in ids}                               # noqa: E731
    tr, te = sub(D["tr"]), sub(D["te"])
    ev = PredEval(mm, te, D["Beta"], D["linear"])
    res = {}

    sal = [(t, k) for t in TAUS for k in KAPPAS]
    sid = {c: f"tau{c[0]:g}_k{c[1]:g}" for c in sal}
    fo_sowl, fo_sal, fo_bq, c50b = [], [], [], 0.0
    for fit_ids, val_ids in D["splits"]:
        fs, vs = sub(fit_ids), sub(val_ids)
        f1 = {f"tau{t:g}": win_score(fit_grid(mm, fs, seed, "SOWL", t)(vs), vs, phi) for t in TAUS}
        f2 = {sid[c]: win_score(fit_grid(mm, fs, seed, "SAL", *c)(vs), vs, phi) for c in sal}
        c50b = max(c50b, max(abs(f2[f"tau{t:g}_k0"] - f1[f"tau{t:g}"]) for t in TAUS))
        bp = bq_predict(mm, bq_fit(mm, fs, seed), vs, LAMS)
        fo_sowl.append(f1); fo_sal.append(f2); fo_bq.append({f"lam{l:g}": win_score(bp[l], vs, phi) for l in LAMS})

    ids = [f"tau{t:g}" for t in TAUS]
    cv, ch, nf = choose(fo_sowl, ids)
    full = {i: dict(zip(("V", "mad"), ev(fit_grid(mm, tr, seed, "SOWL", t)(te)))) for t, i in zip(TAUS, ids)}  # diag
    res["Grid-SOWL"] = dict(chosen=ch, cfg=dict(tau_R=TAUS[ids.index(ch)]), V=full[ch]["V"], mad=full[ch]["mad"],
                            V_default=full["tau1"]["V"], cv=cv, folds=fo_sowl, full_rows=full, none_finite=nf)
    ids = [sid[c] for c in sal]
    cv, ch, nf = choose(fo_sal, ids)
    c = sal[ids.index(ch)]
    V, mad = ev(fit_grid(mm, tr, seed, "SAL", *c)(te))
    Vd, _ = ev(fit_grid(mm, tr, seed, "SAL", 1.0, 0.0)(te))
    res["Grid-SAL"] = dict(chosen=ch, cfg=dict(tau_R=c[0], kappa=c[1]), V=V, mad=mad, V_default=Vd, cv=cv, folds=fo_sal,
                           none_finite=nf)
    ids = [f"lam{l:g}" for l in LAMS]
    cv, ch, nf = choose(fo_bq, ids)
    fit = bq_fit(mm, tr, seed)
    bp = bq_predict(mm, fit, te, LAMS)
    full = {i: dict(zip(("V", "mad"), ev(bp[l]))) for l, i in zip(LAMS, ids)}                                # diag
    res["Broadcast-Q"] = dict(chosen=ch, cfg=dict(lambda_support=LAMS[ids.index(ch)]), V=full[ch]["V"],
                              mad=full[ch]["mad"], V_default=full["lam0.05"]["V"], cv=cv, folds=fo_bq, full_rows=full,
                              none_finite=nf)
    rec = dict(setting=setting, N=N, seed=seed, phi=phi, n_splits=len(D["splits"]), res=res, C50b=c50b)
    if check_bq:                                                                                              # C50d
        q, beh, grid = fit
        ref, _ = mm.predict_broadcast_q_regression(te, q, beh, window_num=W, q_grid_step=.25, lambda_support=.05)
        rec["C50d"] = max(float(np.max(np.abs(np.asarray(ref[p][j]) - bp[.05][p][j]))) for p in te for j in range(len(te[p])))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", default="runs/comparators")
    ap.add_argument("--check-bq", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in [Path(__file__), Path(o47.__file__), Path(tl.__file__), Path(a.src) / "modeling_methods.py"]}
    for seed in a.seeds:
        dest = out / f"{a.setting}_N{a.N}_s{seed}.json"
        if dest.exists():
            continue
        tic = time.time()
        rec = run(mm, a.setting, a.N, seed, a.check_bq)
        rec.update(code=code, seconds=time.time() - tic)
        dest.write_text(json.dumps(rec, indent=1, default=float))
        r = rec["res"]
        print(f"{a.setting} N={a.N} seed={seed} " + " ".join(f"{k}={v['V']:.2f}({v['chosen']};def {v['V_default']:.2f})"
                                                           for k, v in r.items())
              + f" C50b={rec['C50b']:.1e}" + (f" C50d={rec['C50d']:.1e}" if "C50d" in rec else "")
              + f" | {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
