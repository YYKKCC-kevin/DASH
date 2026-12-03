#!/usr/bin/env python3
"""Primary-reconstruction version (R) of DASH-IDR (P) in the shared-bias design.

python reconstruction.py --src ../../src/simulation --setting Linear --cond aligned --N 100 --seed 600 --out runs/reconstruction
  -> <out>/<setting>_<cond>_N<N>_s<seed>.json
R uses P's working reward model, critic, policy network, candidates and cross-validation, and replaces the auxiliary step
reward in the step weight by the step reward of the fitted reward model.  P is refitted in the same run and compared with
the stored run of critic_ablation.py (--ref), which also supplies the network and bandwidth chosen for AUX-IDR (Linear).
The paper uses seeds 600-649, N = 100, 500, 1000 and the conditions aligned and b1.2."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import critic_ablation as ca
import critic_design as cd
import critic_fit
import cv_fitters
import fitters as tl
import main_linear
import main_nonlinear as mn

CONDS = {"aligned": 0.0, "b1.2": 1.2}


class FitterR(critic_fit.Fitter55):
    """Fitter55 whose critic() can hand the policy stage the reconstructed step reward instead of the auxiliary reward."""

    use_rhat = False

    def critic(self, lr_q, depth_for_rng=0):
        pre = super().critic(lr_q, depth_for_rng)
        if not self.use_rhat:
            return pre
        key = (lr_q, depth_for_rng, self.mode, str(self.rkw), str(self.qkw))
        rk = ("R",) + key
        if rk not in self.crit_cache:
            rows, rhat = self.diag55[key]["rows"], self.diag55[key]["rhat"]
            out = []
            for j, p in enumerate(pre):
                if p is None:
                    out.append(None)
                    continue
                X, A, R2, W, adv = p
                ix = rows["j"] == j
                assert int(ix.sum()) == len(A) and np.allclose(X.numpy(), rows["S"][ix], atol=1e-6) \
                    and np.allclose(A.numpy().reshape(-1), rows["A"][ix], atol=1e-6), ("rows do not match", j)
                out.append((X, A, self.torch.tensor(rhat[ix], dtype=R2.dtype).reshape(R2.shape), W, adv))
            self.crit_cache[rk] = out
        return self.crit_cache[rk]


def fitter(mm, torch, sub, phi, seed):
    F = FitterR(mm, torch, sub, phi, seed)
    F.mode, F.rkw, F.qkw = "new", dict(ca.RKW), dict(hidden=(16, 16))
    return F


def run(mm, torch, setting, cond, N, seed, ref):
    linear = setting == "Linear"
    undo = cd.patch(mm, cd.DELTA_B, CONDS[cond])
    try:
        D = mn.setup(mm, setting, N, seed, 1.0)
    finally:
        undo()
    data, phi = D["data"], D["phi_n"]
    ev = cd.Ev54(mm, {p: data[p] for p in D["te"]}, D["Beta"], linear)
    if linear:
        rd, c = 0, ref["res"]["AUX"]["cfg"]
        base = dict(mn.BASE, depth=c["depth"], bw=c["bw"], lr=main_linear.LR)
    else:
        rd, base = 2, dict(mn.BASE, depth=2, lr=cd.NL_LR)
    cands = ca.critic_cands(base)
    ids = [tl.cid(c) for c in cands]
    folds = dict(P=[], R=[])
    for fit_ids, val_ids in D["splits"]:
        F = fitter(mm, torch, {p: data[p] for p in fit_ids}, phi, seed)
        wp = tl.win_packs(data, val_ids)
        for m in folds:
            F.use_rhat = m == "R"
            folds[m].append({i: tl.win_crit(tl.nn_dose(torch, F.dash(c, depth_for_rng=rd)), wp, phi) for c, i in zip(cands, ids)})
    F = fitter(mm, torch, {p: data[p] for p in D["tr"]}, phi, seed)
    res, chosen = {}, {}
    for m in folds:
        _, chosen[m], _, _ = cv_fitters.choose(folds[m], ids)
        cfg = cands[ids.index(chosen[m])]
        F.use_rhat = m == "R"
        res[m] = dict(ev.full(tl.nn_dose(torch, F.dash(cfg, depth_for_rng=rd))), cfg=cfg)
    return dict(res=res, chosen=chosen, abs_diff_P=abs(res["P"]["V"] - ref["res"]["P"]["V"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--setting", choices=["Linear", "Nonlinear"], required=True)
    ap.add_argument("--cond", choices=list(CONDS), required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ref", default="runs/critic_ablation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.seed in range(600, 650), "the paper uses seeds 600-649"
    name = f"{a.setting}_{a.cond}_N{a.N}_s{a.seed}.json"
    dest = Path(a.out) / name
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    ref = json.loads((Path(a.ref) / name).read_text())
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(1)
    import modeling_methods as mm
    tic = time.time()
    rec = run(mm, torch, a.setting, a.cond, a.N, a.seed, ref)
    rec.update(setting=a.setting, cond=a.cond, N=a.N, seed=a.seed, seconds=time.time() - tic)
    dest.write_text(json.dumps(rec, indent=1, default=float))
    print(f"{name} P {rec['res']['P']['V']:.3f} R {rec['res']['R']['V']:.3f} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    main()
