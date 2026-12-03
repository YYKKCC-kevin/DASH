#!/usr/bin/env python3
"""Main simulation, Nonlinear setting (also the data setup shared by the other run scripts).

The Nonlinear setting uses the two-layer configuration NL_CFG for DWL-IDR, AUX-IDR and DASH-IDR.

python main_nonlinear.py --src ../../src/simulation --setting Nonlinear --N 100 --seed 0 --rho 1 --out runs/main_nonlinear   AUX-IDR and DASH-IDR
python main_nonlinear.py --src ../../src/simulation --setting Nonlinear --N 100 --seed 0 --dwl --out runs/main_nonlinear     DWL-IDR (does not depend on rho)
  -> <out>/<setting>_rho<rho>_N<N>_s<seed>.json, <out>/DWL_<setting>_N<N>_s<seed>.json"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.model_selection import KFold

import policy_depth as dp
import cv_fitters
import fitters as tl

FOLDS = 5
DEPTHS = (0, 1, 2)
BASE = dict(link="sigmoid", bw=1.0)
LIN_CANDS = {                                         # grid order = tie order: depth ascending, then lr ascending
    "DWL": [dict(BASE, depth=d, lr=5e-3) for d in DEPTHS],
    "AUX": [dict(BASE, depth=d, lr=5e-3) for d in DEPTHS],
    "DASH": [dict(BASE, depth=d, lr=lr, lr_q=lr, alpha=5.0) for d in DEPTHS for lr in (1e-3, 5e-3)],
}
NL_CFG = {                                            # configuration reported in the paper
    "DWL": dict(BASE, depth=2, lr=5e-3),
    "AUX": dict(BASE, depth=2, lr=5e-3),
    "DASH": dict(BASE, depth=2, lr=1e-3, lr_q=1e-3, alpha=5.0),
}


def n_repeats(N):
    return 5 if N <= 200 else 1                       # repeated cross-validation at small N


def setup(mm, setting, N, seed, rho):
    D = tl.make_data(mm, setting, N, seed, rho)
    tl.strip_step_rewards(D["data"])
    for wins in D["data"].values():                                           # C47a
        for e in wins:
            assert set(e) == set(tl.OBSERVED), sorted(e)
    tr = list(D["tr"])
    D["splits"] = []
    for r in range(n_repeats(N)):
        rs = seed if r == 0 else 1_000_000 + 10 * seed + r
        kf = KFold(n_splits=FOLDS, shuffle=True, random_state=rs)
        D["splits"] += [([tr[i] for i in f], [tr[i] for i in v]) for f, v in kf.split(tr)]
    return D


def references(mm, D, rho):
    test = {p: D["data"][p] for p in D["te"]}
    lin = D["linear"]
    obr = dp.evaluate(mm, test, D["Beta"], rho, lin, lambda j, S, acts: np.asarray(acts, float))[0]
    bestr = dp.evaluate(mm, test, D["Beta"], rho, lin, lambda j, S, acts=None: np.clip(
        [mm.idr(s, aux=False, test=True, overlap=rho, linear=lin) for s in S], tl.LOWER, tl.UPPER))[0]
    return obr, bestr


def fit(F, method, c, depth_rng):
    """Returns {version: policy}."""
    if method == "DWL":
        return {"": F.dwl(c)}
    if method == "AUX":
        po, pf = F.aux_two(c)
        return {"orig": po, "fix": pf}
    return {"": F.dash(c, depth_for_rng=depth_rng)}


def key(method, ver):
    return f"{method}_{ver}" if ver else method


def run_cv(mm, torch, D, seed, ev, method):
    """CV over the candidates, choice per version, refit of every candidate on all training subjects."""
    phi, data = D["phi_n"], D["data"]
    cs = LIN_CANDS[method]
    ids = [tl.cid(c) for c in cs]
    folds = {}
    for fit_ids, val_ids in D["splits"]:
        F = cv_fitters.AuxFitter(mm, torch, {p: data[p] for p in fit_ids}, phi, seed)
        wp = tl.win_packs(data, val_ids)
        sc = {}
        for c, i in zip(cs, ids):
            for ver, pol in fit(F, method, c, 0).items():
                sc.setdefault(ver, {})[i] = tl.win_crit(tl.nn_dose(torch, pol), wp, phi)
        for ver, s in sc.items():
            folds.setdefault(ver, []).append(s)
    Ff = cv_fitters.AuxFitter(mm, torch, {p: data[p] for p in D["tr"]}, phi, seed)
    full = {}
    for c, i in zip(cs, ids):                                                  # diagnostic: every candidate refit
        for ver, pol in fit(Ff, method, c, 0).items():
            V, mad = ev(tl.nn_dose(torch, pol))
            full.setdefault(ver, {})[i] = dict(V=V, mad=mad)
    out = {}
    for ver, fs in folds.items():
        cv, chosen, nf, nu = cv_fitters.choose(fs, ids)
        out[key(method, ver)] = dict(chosen=chosen, cfg=cs[ids.index(chosen)], V=full[ver][chosen]["V"],
                                     mad=full[ver][chosen]["mad"], cv=cv, folds=fs, full_rows=full[ver],
                                     none_finite=nf, n_undefined=nu)
    return out


def run_fixed(mm, torch, D, seed, ev, method):
    """one configuration, fitted on all training subjects."""
    c = NL_CFG[method]
    Ff = cv_fitters.AuxFitter(mm, torch, {p: D["data"][p] for p in D["tr"]}, D["phi_n"], seed)
    out = {}
    for ver, pol in fit(Ff, method, c, c["depth"]).items():
        V, mad = ev(tl.nn_dose(torch, pol))
        out[key(method, ver)] = dict(cfg=c, V=V, mad=mad)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"])
    ap.add_argument("--N", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--dwl", action="store_true", help="DWL only, on the rho 1 data")
    ap.add_argument("--out", default="runs/main_nonlinear")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho = 1.0 if a.dwl else a.rho
    dest = out / (f"DWL_{a.setting}_N{a.N}_s{a.seed}.json" if a.dwl else f"{a.setting}_rho{rho:g}_N{a.N}_s{a.seed}.json")
    if dest.exists():
        print("exists", dest)
        return
    tic = time.time()
    D = setup(mm, a.setting, a.N, a.seed, rho)
    ev = tl.Evaluator(mm, {p: D["data"][p] for p in D["te"]}, D["Beta"], rho, D["linear"])
    obr, bestr = references(mm, D, rho)
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in [Path(__file__), Path(tl.__file__), Path(cv_fitters.__file__), Path(dp.__file__),
                      Path(a.src) / "modeling_methods.py"]}
    rec = dict(setting=a.setting, rho=rho, N=a.N, seed=a.seed, aux="original", folds_k=FOLDS,
               n_repeats=n_repeats(a.N) if a.setting == "Linear" else 0, crit="win", phi_n=D["phi_n"], obr=obr,
               bestr=bestr, code=code)
    methods = ["DWL"] if a.dwl else ["AUX", "DASH"]
    for m in methods:
        rec.update(run_cv(mm, torch, D, a.seed, ev, m) if a.setting == "Linear" else run_fixed(mm, torch, D, a.seed, ev, m))
    rec["seconds"] = time.time() - tic
    dest.write_text(json.dumps(rec, default=float))
    vals = {k: round(v["V"], 2) for k, v in rec.items() if isinstance(v, dict) and "V" in v}
    print(f"done {dest.name} {vals} | {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
