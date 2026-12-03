#!/usr/bin/env python3
"""No-critic arm: DASH-IDR with alpha_sh = 0 and everything else unchanged, N = 1000, both settings.

python ablation_no_critic.py --src ../../src/simulation --setting Linear --rho 0.6 --seeds 0 1 --out runs/ablation_no_critic
  -> <out>/<setting>_rho<rho>_N1000_s<seed>.json
Configurations come from the output of main_linear.py (Linear) and from NL_CFG (Nonlinear)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import ablation_linear as a52
import cv_fitters
import main_nonlinear as o47
import fitters as tl

N = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--ref-lin", default="runs/main_linear")
    ap.add_argument("--ref-nl", default="runs/main_nonlinear")
    ap.add_argument("--out", default="runs/ablation_no_critic")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    import aux_design
    if a.setting == "Linear":
        aux_design.patch(mm, "mix2")                                           # as main_linear.py
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in [Path(__file__), Path(a52.__file__), Path(o47.__file__), Path(cv_fitters.__file__), Path(tl.__file__),
                      Path(aux_design.__file__), Path(a.src) / "modeling_methods.py"]}
    ref_dir = a.ref_lin if a.setting == "Linear" else a.ref_nl
    for seed in a.seeds:
        dest = out / f"{a.setting}_rho{a.rho:g}_N{N}_s{seed}.json"
        if dest.exists():
            continue
        tic = time.time()
        c, rng_depth, v_rep = a52.config(a.setting, a.rho, seed, a.ref_lin, a.ref_nl)
        ref = json.loads((Path(ref_dir) / f"{a.setting}_rho{a.rho:g}_N{N}_s{seed}.json").read_text())
        v_aux = float(ref["AUX_fix"]["V"])
        D = o47.setup(mm, a.setting, N, seed, a.rho)                          # same data, strip and split as 49a / 52b
        data = D["data"]
        ev = tl.Evaluator(mm, {p: data[p] for p in D["te"]}, D["Beta"], a.rho, D["linear"])
        full = {p: data[p] for p in D["tr"]}
        F = cv_fitters.AuxFitter(mm, torch, full, D["phi_n"], seed)
        res = {}
        V, mad = ev(tl.nn_dose(torch, F.dash(c, depth_for_rng=rng_depth)))
        res["DASH"] = dict(V=V, mad=mad)
        V, mad = ev(tl.nn_dose(torch, F.dash(dict(c, alpha=0.0), depth_for_rng=rng_depth)))
        res["A0"] = dict(V=V, mad=mad)
        rec = dict(setting=a.setting, rho=a.rho, N=N, seed=seed, cfg=c, rng_depth=rng_depth, res=res, V_reported=v_rep,
                   V_AUX_fix=v_aux, C53a=abs(res["DASH"]["V"] - v_rep) < 1e-6,
                   C53b=(res["A0"]["V"] == res["DASH"]["V"]) if c["alpha"] == 0 else None, code=code, seconds=time.time() - tic)
        dest.write_text(json.dumps(rec, indent=1, default=float))
        print(f"{a.setting} rho={a.rho:g} seed={seed} a={c['alpha']:g} d={c['depth']} "
              + " ".join(f"{k}={v['V']:.2f}" for k, v in res.items())
              + f" AUX={v_aux:.2f} | reported {v_rep:.2f} C53a={rec['C53a']} C53b={rec['C53b']} | {rec['seconds']:.0f}s",
              flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
