#!/usr/bin/env python3
"""Component ablation, Linear setting, N = 1000.  Variants as in ablation_parts.py.

python ablation_linear.py --src ../../src/simulation --setting Linear --rho 0.6 --seeds 0 1 --ref-lin runs/main_linear --out runs/ablation_linear
  -> <out>/<setting>_rho<rho>_N1000_s<seed>.json
--ref-lin holds the output of main_linear.py; the DASH variant uses the configuration chosen there and is checked against it."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import ablation_parts as a45
import cv_fitters
import main_nonlinear as o47
import fitters as tl

N = 1000


def config(setting, rho, seed, ref_lin, ref_nl):
    """Returns (cfg, depth_for_rng, reported DASH V)."""
    if setting == "Linear":
        r = json.loads((Path(ref_lin) / f"Linear_rho{rho:g}_N{N}_s{seed}.json").read_text())
        assert r["aux"] == "mix2" and "bws" in r                             # output of main_linear.py
        d = r["DASH_cv"]["cfg"]
        assert (d["depth"], d["bw"]) == (r["AUX_fix"]["cfg"]["depth"], r["AUX_fix"]["cfg"]["bw"])
        c = dict(o47.BASE, depth=d["depth"], bw=float(d["bw"]), lr=5e-3, lr_q=5e-3, alpha=float(d["alpha"]))
        assert tl.cid(c) == r["DASH_cv"]["chosen"], (tl.cid(c), r["DASH_cv"]["chosen"])
        return c, 0, float(r["DASH_cv"]["V"])
    r = json.loads((Path(ref_nl) / f"Nonlinear_rho{rho:g}_N{N}_s{seed}.json").read_text())
    assert r["aux"] == "original"
    c = dict(o47.NL_CFG["DASH"])
    assert r["DASH"]["cfg"] == c, (r["DASH"]["cfg"], c)
    return c, c["depth"], float(r["DASH"]["V"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--ref-lin", default="runs/main_linear")
    ap.add_argument("--ref-nl", default="runs/main_nonlinear")
    ap.add_argument("--out", default="runs/ablation_linear")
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
            for p in [Path(__file__), Path(a45.__file__), Path(o47.__file__), Path(cv_fitters.__file__), Path(tl.__file__),
                      Path(aux_design.__file__), Path(a.src) / "modeling_methods.py"]}
    for seed in a.seeds:
        dest = out / f"{a.setting}_rho{a.rho:g}_N{N}_s{seed}.json"
        if dest.exists():
            continue
        tic = time.time()
        c, rng_depth, v_rep = config(a.setting, a.rho, seed, a.ref_lin, a.ref_nl)
        D = o47.setup(mm, a.setting, N, seed, a.rho)                          # same data, strip and split as 49a
        data = D["data"]
        ev = tl.Evaluator(mm, {p: data[p] for p in D["te"]}, D["Beta"], a.rho, D["linear"])
        full = {p: data[p] for p in D["tr"]}
        res = {}
        F = cv_fitters.AuxFitter(mm, torch, full, D["phi_n"], seed)
        V, mad = ev(tl.nn_dose(torch, F.dash(c, depth_for_rng=rng_depth)))
        res["DASH"] = dict(V=V, mad=mad)
        pre = F.critic(c["lr_q"], rng_depth)
        w_dash = [None if p is None else torch.clamp(p[2] - c["alpha"] * p[4], min=1e-6) for p in pre]
        w_crit = [None if p is None else torch.clamp(-c["alpha"] * p[4], min=1e-6) for p in pre]
        num = sum(float(w.sum()) for w in w_dash if w is not None)
        den = sum(float(w.sum()) for w in w_crit if w is not None)
        w_crit = [None if w is None else w * (num / den) for w in w_crit]
        V, mad = ev(a45.weighted_policy(F, c, rng_depth, w_crit))
        res["CRIT"] = dict(V=V, mad=mad)
        V, mad = ev(a45.grid_policy(F, c, rng_depth, w_dash, seed))
        res["GRID"] = dict(V=V, mad=mad)
        aux_sub = deepcopy(full)                                                      # variant (b): aux window sums
        for wins in aux_sub.values():
            for e in wins:
                e["value_diff"] = float(np.sum(np.asarray(e["reward2"], float)))
        Fa = cv_fitters.AuxFitter(mm, torch, aux_sub, D["phi_n"], seed)
        V, mad = ev(tl.nn_dose(torch, Fa.dash(c, depth_for_rng=rng_depth)))
        res["AUXQ"] = dict(V=V, mad=mad)
        rec = dict(setting=a.setting, rho=a.rho, N=N, seed=seed, cfg=c, rng_depth=rng_depth, res=res, V_reported=v_rep,
                   C52a=abs(res["DASH"]["V"] - v_rep) < 1e-6, crit_scale=num / den, code=code, seconds=time.time() - tic)
        dest.write_text(json.dumps(rec, indent=1, default=float))
        print(f"{a.setting} rho={a.rho:g} seed={seed} a={c['alpha']:g} d={c['depth']} "
              + " ".join(f"{k}={v['V']:.2f}" for k, v in res.items())
              + f" | reported {v_rep:.2f} C52a={rec['C52a']} | {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
