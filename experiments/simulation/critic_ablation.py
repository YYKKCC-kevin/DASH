#!/usr/bin/env python3
"""Critic ablation: DASH-IDR with the critic fitted to the primary outcome (P), to the auxiliary reward (A), or without a critic (A0).

python critic_ablation.py --src ../../src/simulation --setting Linear --N 1000 --seed 600 --cond b1.2 --out runs/critic_ablation
  -> <out>/<setting>_<cond>_N<N>_s<seed>.json
The paper uses seeds 600-649, N = 100, 500, 1000 and the conditions aligned and b1.2."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

import main_linear
import critic_fit as c55
import cv_fitters
import main_nonlinear as o47
import critic_design as s54
import fitters as tl

ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 25.0, 100.0, 400.0)      # 54o (= the 55j D4 grid)
LRQ = s54.LRQ
RKW = dict(arch="shared", hidden=(8, 8), patience=300, max_ep=6000, n_init=5)      # 55h / 55i


def fitter55(mm, torch, sub, phi, seed):
    F = c55.Fitter55(mm, torch, sub, phi, seed)
    F.mode, F.rkw, F.qkw = "new", dict(RKW), dict(hidden=(16, 16))
    return F


def critic_cands(base):
    return [dict(base, alpha=a, lr_q=q) for a in ALPHAS for q in LRQ if not (a == 0.0 and q != LRQ[0])]


def cv_pick55(mm, torch, D, seed, cands, rd, fit_data):
    """critic_design.cv_pick with the critic of critic_fit.py fitted on each fold's fitting part."""
    phi, ids = D["phi_n"], [tl.cid(c) for c in cands]
    folds = []
    for fit_ids, val_ids in D["splits"]:
        F = fitter55(mm, torch, {p: fit_data[p] for p in fit_ids}, phi, seed)
        wp = tl.win_packs(D["data"], val_ids)
        folds.append({i: tl.win_crit(tl.nn_dose(torch, F.dash(c, depth_for_rng=rd)), wp, phi) for c, i in zip(cands, ids)})
    cv, chosen, nf, nu = cv_fitters.choose(folds, ids)
    return cands[ids.index(chosen)], dict(chosen=chosen, cv=cv, none_finite=nf, n_undefined=nu)


def fit_info(F):
    return {f"{k[0]:g}": dict(reward={x: y for x, y in v["reward"].items() if x != "restarts"},
                              critic={x: y for x, y in v["critic"].items() if x != "rounds"})
            for k, v in getattr(F, "diag55", {}).items()}


def run(mm, torch, setting, N, seed, delta_a):
    linear = setting == "Linear"
    undo = s54.patch(mm, s54.DELTA_B, delta_a)
    try:
        D = o47.setup(mm, setting, N, seed, 1.0)
    finally:
        undo()
    data, tr = D["data"], D["tr"]
    ev = s54.Ev54(mm, {p: data[p] for p in D["te"]}, D["Beta"], linear)
    Xtr, Atr = s54.train_steps(D)
    inR = Xtr[:, 4] > 0
    gap = Atr - s54.mbar(mm, Xtr, linear)
    out = dict(C54b=dict(share_R=float(inR.mean()), mean_gap_R=float(gap[inR].mean()), mean_gap_out=float(gap[~inR].mean())))
    res, sel = {}, {}
    pol = lambda m: tl.nn_dose(torch, m)                                               # noqa: E731

    res["Observed"] = ev.full(lambda j, S: ev.A[j])
    res["Oracle"] = ev.full(lambda j, S: ev.D[j])
    bc = (LinearRegression() if linear else HistGradientBoostingRegressor(random_state=seed)).fit(Xtr, Atr)
    res["BC"] = ev.full(lambda j, S: bc.predict(np.asarray(S, float)))

    aux_sub = deepcopy(data)                                                            # A: aux window sums
    for wins in aux_sub.values():
        for e in wins:
            e["value_diff"] = float(np.sum(np.asarray(e["reward2"], float)))
    full = {p: data[p] for p in tr}
    Fb = cv_fitters.AuxFitter(mm, torch, full, D["phi_n"], seed)                           # DWL / AUX, as critic_design
    Ff = fitter55(mm, torch, full, D["phi_n"], seed)
    Fa = fitter55(mm, torch, {p: aux_sub[p] for p in tr}, D["phi_n"], seed)

    if linear:
        rd = 0
        c, sel["DWL"] = s54.cv_pick(mm, torch, D, seed, main_linear.GRID, lambda F, c: F.dwl(c), data)
        res["DWL"] = dict(ev.full(pol(Fb.dwl(c))), cfg=c)
        c, sel["AUX"] = s54.cv_pick(mm, torch, D, seed, main_linear.GRID, lambda F, c: F.aux_two(c)[1], data)
        res["AUX"] = dict(ev.full(pol(Fb.aux_two(c)[1])), cfg=c)
        base = dict(o47.BASE, depth=c["depth"], bw=c["bw"], lr=main_linear.LR)
    else:
        rd = 2
        for lr, tag in ((s54.NL_LR, ""), (5e-3, "_lr5e-3")):
            c = dict(o47.BASE, depth=2, lr=lr)
            res["DWL" + tag] = dict(ev.full(pol(Fb.dwl(c))), cfg=c)
            res["AUX" + tag] = dict(ev.full(pol(Fb.aux_two(c)[1])), cfg=c)
        base = dict(o47.BASE, depth=2, lr=s54.NL_LR)
    cands = critic_cands(base)
    c0 = cands[0]
    assert c0["alpha"] == 0.0
    p_a0 = Ff.dash(c0, depth_for_rng=rd)
    res["A0"] = dict(ev.full(pol(p_a0)), cfg=c0)
    cP, sel["P"] = cv_pick55(mm, torch, D, seed, cands, rd, data)
    cA, sel["A"] = cv_pick55(mm, torch, D, seed, cands, rd, aux_sub)
    res["P"] = dict(ev.full(pol(Ff.dash(cP, depth_for_rng=rd))), cfg=cP)
    res["A"] = dict(ev.full(pol(Fa.dash(cA, depth_for_rng=rd))), cfg=cA)
    diag = {}
    for name, F, cc in (("P", Ff, cP), ("A", Fa, cA)):                                 # diagnostic rows (never selected on)
        diag[name] = dict(by_alpha={tl.cid(x): ev.full(pol(F.dash(x, depth_for_rng=rd)))["V"] for x in cands},
                          spearman=s54.critic_diag(mm, F, dict(cc, lr_q=cc["lr_q"]), rd, linear))
    te_S = {j: ev.S[j] for j in ev.S}
    pa0 = Fa.dash(c0, depth_for_rng=rd)
    c54c = max(float(np.abs(pol(p_a0)(j, te_S[j]) - pol(pa0)(j, te_S[j])).max()) for j in te_S)
    out.update(res=res, selection=sel, diag=diag, C54c_max_abs_A0_vs_Aalpha0=c54c,
               C54d_V_equal=abs(res["A0"]["V"] - ev(pol(p_a0))[0]) < 1e-12, phi_n=D["phi_n"],
               critic_fit=dict(P=fit_info(Ff), A=fit_info(Fa)), alphas=ALPHAS, rkw=RKW)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cond", default="aligned")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.seed in range(600, 650), "the paper uses seeds 600-649"
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    delta_a = 0.0 if a.cond == "aligned" else float(a.cond[1:])
    dest = out / f"{a.setting}_{a.cond}_N{a.N}_s{a.seed}.json"
    if dest.exists():
        return
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in [Path(__file__), Path(s54.__file__), Path(c55.__file__), Path(main_linear.__file__), Path(o47.__file__),
                      Path(cv_fitters.__file__), Path(tl.__file__), Path(a.src) / "modeling_methods.py"]}
    tic = time.time()
    rec = run(mm, torch, a.setting, a.N, a.seed, delta_a)
    rec.update(setting=a.setting, N=a.N, seed=a.seed, cond=a.cond, delta_a=delta_a, delta_b=s54.DELTA_B, code=code, seconds=time.time() - tic)
    dest.write_text(json.dumps(rec, indent=1, default=float))
    r = rec["res"]
    print(f"{a.setting} {a.cond} N={a.N} s={a.seed} | " + " ".join(f"{k}={v['V']:.2f}/{v['r_R']:.2f}" for k, v in r.items())
          + f" | P {rec['selection']['P']['chosen']} A {rec['selection']['A']['chosen']} | {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
