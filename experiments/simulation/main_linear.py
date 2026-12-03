#!/usr/bin/env python3
"""Main simulation, Linear setting (auxiliary design "mix2").

DWL-IDR and AUX-IDR choose the depth in {0, 1, 2} and the bandwidth multiplier in {.5, 1, 2} by cross-validation on the
window criterion.  DASH-IDR takes the depth and multiplier of AUX-IDR and chooses alpha_sh by the same cross-validation
(key "DASH_cv" in the output).

python main_linear.py --src ../../src/simulation --N 100 --seed 0 --rho 0.6 --out runs/main_linear      AUX-IDR and DASH-IDR
python main_linear.py --src ../../src/simulation --N 100 --seed 0 --dwl --out runs/main_linear          DWL-IDR (does not depend on rho)
  -> <out>/Linear_rho<rho>_N<N>_s<seed>.json, <out>/DWL_Linear_N<N>_s<seed>.json"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import aux_design
import policy_depth as dp
import cv_fitters
import alpha_cv as m48
import main_nonlinear as o47
import fitters as tl

BWS = (0.5, 1.0, 2.0)
LR = 5e-3
GRID = [dict(o47.BASE, depth=d, lr=LR, bw=b) for d in o47.DEPTHS for b in BWS]   # depth ascending, then bw ascending


def dash_cands(depth, bw):
    return [dict(o47.BASE, depth=depth, bw=bw, lr=LR, lr_q=LR, alpha=a) for a in m48.ALPHAS]


def cv_with(mm, torch, D, seed, ev, method, cands):
    saved = o47.LIN_CANDS[method]
    o47.LIN_CANDS[method] = cands
    try:
        return o47.run_cv(mm, torch, D, seed, ev, method)
    finally:
        o47.LIN_CANDS[method] = saved


def run_main(mm, torch, N, seed, rho):
    D0 = tl.make_data(mm, "Linear", N, seed, rho)                             # unpatched, for C51a (= C48a)
    ref = m48.raw_fields(D0)
    del D0
    orig_idr = mm.idr
    aux_design.patch(mm, "mix2")
    try:
        mm._aux_mix_count = [0, 0]
        D1 = tl.make_data(mm, "Linear", N, seed, rho)
        share = mm._aux_mix_count[1] / max(mm._aux_mix_count[0], 1)
        assert m48.same_fields(ref, m48.raw_fields(D1)), "C51a: mix2 changed state, dose or primary reward"
        del D1, ref
        D = o47.setup(mm, "Linear", N, seed, rho)
        ev = tl.Evaluator(mm, {p: D["data"][p] for p in D["te"]}, D["Beta"], rho, D["linear"])
        obr, bestr = o47.references(mm, D, rho)
        out = cv_with(mm, torch, D, seed, ev, "AUX", GRID)
        cfg = out["AUX_fix"]["cfg"]
        dc = cv_with(mm, torch, D, seed, ev, "DASH", dash_cands(cfg["depth"], cfg["bw"]))["DASH"]
        a5 = dash_cands(cfg["depth"], cfg["bw"])[m48.ALPHAS.index(5.0)]
        out["DASH_cv"] = dict(dc, rule="AUX depth and bw multiplier, lr 5e-3, alpha by CV (paper rule)")
        out["DASH"] = dict(rule="AUX depth and bw multiplier, lr 5e-3, alpha 5",
                           chosen=tl.cid(a5), cfg=a5, V=dc["full_rows"][tl.cid(a5)]["V"],
                           mad=dc["full_rows"][tl.cid(a5)]["mad"])
        return D, obr, bestr, share, out
    finally:
        mm.idr = orig_idr


def run_dwl(mm, torch, N, seed):
    D = o47.setup(mm, "Linear", N, seed, 1.0)                                  # DWL reads no aux
    ev = tl.Evaluator(mm, {p: D["data"][p] for p in D["te"]}, D["Beta"], 1.0, D["linear"])
    obr, bestr = o47.references(mm, D, 1.0)
    return D, obr, bestr, cv_with(mm, torch, D, seed, ev, "DWL", GRID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--dwl", action="store_true")
    ap.add_argument("--out", default="runs/main_linear")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho = 1.0 if a.dwl else a.rho
    dest = out / (f"DWL_Linear_N{a.N}_s{a.seed}.json" if a.dwl else f"Linear_rho{rho:g}_N{a.N}_s{a.seed}.json")
    if dest.exists():
        print("exists", dest)
        return
    tic = time.time()
    if a.dwl:
        D, obr, bestr, res = run_dwl(mm, torch, a.N, a.seed)
        share = None
    else:
        D, obr, bestr, share, res = run_main(mm, torch, a.N, a.seed, rho)
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in [Path(__file__), Path(m48.__file__), Path(o47.__file__), Path(aux_design.__file__),
                      Path(tl.__file__), Path(cv_fitters.__file__), Path(dp.__file__), Path(a.src) / "modeling_methods.py"]}
    rec = dict(setting="Linear", rho=rho, N=a.N, seed=a.seed, aux="mix2", systematic_share=share,
               expected_share=None if a.dwl else aux_design.mix2_weight(rho), folds_k=o47.FOLDS,
               n_repeats=o47.n_repeats(a.N), crit="win", phi_n=D["phi_n"], bws=list(BWS), obr=obr, bestr=bestr,
               code=code)
    rec.update(res)
    rec["seconds"] = time.time() - tic
    dest.write_text(json.dumps(rec, default=float))
    vals = {k: (round(v["V"], 2), v.get("chosen")) for k, v in rec.items() if isinstance(v, dict) and "V" in v}
    print(f"done {dest.name} share {share} C51b {rec['C51b']['max_abs_diff']} {vals} | {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
