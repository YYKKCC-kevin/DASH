#!/usr/bin/env python3
"""Second run of the shared-bias design with every setting fixed in advance (Web Appendix O, Web Tables 12 and 13).

python second_run.py --src ../../src/simulation --setting Linear --delta 0.7 --N 500 --seed 1000 --out runs/second_run
  -> <out>/<setting>_b<delta>_N<N>_s<seed>.json
One job fits DWL-IDR and AUX-IDR as critic_ablation.py does, and DASH-IDR (P), the no-critic version (A0) and the
primary-reconstruction version (R) as reconstruction.py does, with P and R selected on the same fold fits.  The
auxiliary-critic version is not refitted.  The paper uses seeds 1000-1049, N = 100, 500, 1000 and auxiliary shifts
.7 and 1.2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import critic_ablation as ca
import critic_design as cd
import critic_fit
import cv_fitters
import fitters as tl
import main_linear
import main_nonlinear as mn
import reconstruction

DELTAS = (0.7, 1.2)
NS = (100, 500, 1000)
SEEDS = range(1000, 1050)


def cv_both(mm, torch, D, seed, cands, rd):
    """Cross-validation of P and R on the same fold fits (the critic is shared)."""
    phi, ids, data = D["phi_n"], [tl.cid(c) for c in cands], D["data"]
    fp, fr = [], []
    for fit_ids, val_ids in D["splits"]:
        F = reconstruction.fitter(mm, torch, {p: data[p] for p in fit_ids}, phi, seed)
        wp = tl.win_packs(data, val_ids)
        F.use_rhat = False
        fp.append({i: tl.win_crit(tl.nn_dose(torch, F.dash(c, depth_for_rng=rd)), wp, phi) for c, i in zip(cands, ids)})
        F.use_rhat = True
        fr.append({i: tl.win_crit(tl.nn_dose(torch, F.dash(c, depth_for_rng=rd)), wp, phi) for c, i in zip(cands, ids)})
    sel = {}
    for name, folds in (("P", fp), ("R", fr)):
        cv, chosen, nf, nu = cv_fitters.choose(folds, ids)
        sel[name] = (cands[ids.index(chosen)], dict(chosen=chosen, cv=cv, none_finite=nf, n_undefined=nu))
    return sel


def run(mm, torch, setting, N, seed, delta_a):
    linear = setting == "Linear"
    undo = cd.patch(mm, cd.DELTA_B, delta_a)
    try:
        D = mn.setup(mm, setting, N, seed, 1.0)
    finally:
        undo()
    data, tr = D["data"], D["tr"]
    ev = cd.Ev54(mm, {p: data[p] for p in D["te"]}, D["Beta"], linear)
    Xtr, Atr = cd.train_steps(D)
    inR = Xtr[:, 4] > 0
    gap = Atr - cd.mbar(mm, Xtr, linear)
    out = dict(C54b=dict(share_R=float(inR.mean()), mean_gap_R=float(gap[inR].mean()), mean_gap_out=float(gap[~inR].mean())))
    pol = lambda m: tl.nn_dose(torch, m)                                               # noqa: E731
    res, sel = {}, {}
    res["Observed"] = ev.full(lambda j, S: ev.A[j])
    res["Oracle"] = ev.full(lambda j, S: ev.D[j])
    full = {p: data[p] for p in tr}
    Fb = cv_fitters.AuxFitter(mm, torch, full, D["phi_n"], seed)                       # DWL / AUX, as critic_ablation.py
    Ff = reconstruction.fitter(mm, torch, full, D["phi_n"], seed)                     # P / A0 / R, as reconstruction.py
    if linear:
        rd = 0
        c, sel["DWL"] = cd.cv_pick(mm, torch, D, seed, main_linear.GRID, lambda F, c: F.dwl(c), data)
        res["DWL"] = dict(ev.full(pol(Fb.dwl(c))), cfg=c)
        c, sel["AUX"] = cd.cv_pick(mm, torch, D, seed, main_linear.GRID, lambda F, c: F.aux_two(c)[1], data)
        res["AUX"] = dict(ev.full(pol(Fb.aux_two(c)[1])), cfg=c)
        base = dict(mn.BASE, depth=c["depth"], bw=c["bw"], lr=main_linear.LR)
    else:
        rd = 2
        base = dict(mn.BASE, depth=2, lr=cd.NL_LR)
        res["DWL"] = dict(ev.full(pol(Fb.dwl(base))), cfg=base)
        res["AUX"] = dict(ev.full(pol(Fb.aux_two(base)[1])), cfg=base)
    cands = ca.critic_cands(base)
    assert cands[0]["alpha"] == 0.0
    both = cv_both(mm, torch, D, seed, cands, rd)
    cP, cR = both["P"][0], both["R"][0]
    sel.update({k: v[1] for k, v in both.items()})
    Ff.use_rhat = False
    res["A0"] = dict(ev.full(pol(Ff.dash(cands[0], depth_for_rng=rd))), cfg=cands[0])
    res["P"] = dict(ev.full(pol(Ff.dash(cP, depth_for_rng=rd))), cfg=cP)
    fit = ca.fit_info(Ff)
    Ff.use_rhat = True
    res["R"] = dict(ev.full(pol(Ff.dash(cR, depth_for_rng=rd))), cfg=cR)
    res["R_alpha0"] = dict(ev.full(pol(Ff.dash(cands[0], depth_for_rng=rd))), cfg=cands[0])     # diagnostic only
    out.update(res=res, selection=sel, critic_fit=fit, phi_n=D["phi_n"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--delta", type=float, choices=DELTAS, required=True)
    ap.add_argument("--N", type=int, choices=NS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.seed in SEEDS, "the paper uses seeds 1000-1049"
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{a.setting}_b{a.delta:g}_N{a.N}_s{a.seed}.json"
    if dest.exists():
        return
    mods = [reconstruction, ca, cd, critic_fit, main_linear, mn, cv_fitters, tl]
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in [Path(__file__)] + [Path(m.__file__) for m in mods] + [Path(a.src) / "modeling_methods.py"]}
    tic = time.time()
    rec = run(mm, torch, a.setting, a.N, a.seed, a.delta)
    rec.update(setting=a.setting, N=a.N, seed=a.seed, delta_a=a.delta, delta_b=cd.DELTA_B, code=code, seconds=time.time() - tic)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.rename(dest)
    r = rec["res"]
    print(f"{dest.name} " + " ".join(f"{k} {r[k]['V']:.3f}" for k in ("P", "DWL", "A0", "R")) + f" {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
