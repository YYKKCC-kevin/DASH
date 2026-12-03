#!/usr/bin/env python3
"""Variants of the component ablation, imported by ablation_linear.py and ablation_nonlinear.py.

DASH (reproduces the reported fit), CRIT (critic only), AUXQ (critic fitted to window sums of the auxiliary reward) and
GRID (DASH-IDR weights with a classifier over the dose grid {0, .5, ..., 5})."""
from copy import deepcopy
import sys

import numpy as np

import fitters as tl

N = 1000
GRID = np.arange(0.0, 5.0 + 1e-9, 0.5)


def config(tab, setting, rho, seed):
    r = tab[(tab.design == "mix2") & (tab.setting == setting) & np.isclose(tab.rho, rho) & (tab.N == N)
            & (tab.seed == seed) & (tab.method == "DASH")]
    assert len(r) == 1, (setting, rho, seed, len(r))
    r = r.iloc[0]
    if setting == "Linear":      # fitters final: Ffull.fit("DASH", cfg) -> critic(lr_q, depth_for_rng=0)
        return dict(link=r.link, depth=int(r.depth), lr=float(r.lr), bw=float(r.bw), alpha=float(r.alpha),
                    lr_q=float(r.lr_q)), 0
    # nonlin_cv.fit_alphas: critic(lr, depth), dash(link sigmoid, bw 1, lr_q = lr, depth_for_rng = depth)
    return dict(link="sigmoid", depth=int(r.depth), lr=float(r.lr), bw=1.0, alpha=float(r.alpha), lr_q=float(r.lr)), int(r.depth)


def fit_loop(torch, params, loss_fn, lr):
    """The optimiser and stopping rule of fitters.Fitter.dash."""
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    best, wait, state = float("inf"), 0, None
    for _ in range(1, 501):
        opt.zero_grad(set_to_none=True)
        tot = loss_fn()
        tot.backward()
        opt.step()
        cur = float(tot.detach().cpu())
        if cur < best - 1e-8:
            best, wait, state = cur, 0, True
            yield "improved"
        else:
            wait += 1
            if wait >= 15:
                break


def weighted_policy(F, c, rng_depth, weights):
    """Fitter.dash with the step weights given (list over windows)."""
    mm, torch = F.mm, F.torch
    pre = F.critic(c["lr_q"], rng_depth)
    policy = mm.WindowedDoseNet(tl.WINDOW_NUM, tl.DIM, hidden=tl.DEPTHS[c["depth"]], dmax=tl.UPPER, link=c["link"]).to(F.dev)
    policy.load_state_dict(F.init[c["depth"]], strict=False)
    phi = F.phi_n * c["bw"]

    def loss():
        tot = torch.tensor(0.0)
        for j, p in enumerate(pre):
            if p is None:
                continue
            X, A, _, W, _ = p
            tot = tot + (W * weights[j] * mm.smooth_bartlett_loss(A, policy(j, X), phi, eta=mm.SMOOTH_BARTLETT_ETA)).sum()
        return tot
    best = None
    for _ in fit_loop(torch, policy.parameters(), loss, c["lr"]):
        best = deepcopy(policy.state_dict())
    if best is not None:
        policy.load_state_dict(best)
    return tl.nn_dose(torch, policy)


def grid_policy(F, c, rng_depth, weights, seed):
    """Variant (c): per-window classifier over GRID with the DASH weights, weighted cross-entropy."""
    mm, torch = F.mm, F.torch
    pre = F.critic(c["lr_q"], rng_depth)
    mm.set_global_seed(seed, deterministic=False)
    nets = torch.nn.ModuleList([mm.MLP(tl.DIM, hidden=tl.DEPTHS[c["depth"]], out_dim=len(GRID)) for _ in range(tl.WINDOW_NUM)])
    G = torch.tensor(GRID, dtype=torch.float32)
    ys = [None if p is None else torch.argmin((p[1][:, None] - G[None, :]).abs(), dim=1) for p in pre]
    ce = torch.nn.functional.cross_entropy

    def loss():
        tot = torch.tensor(0.0)
        for j, p in enumerate(pre):
            if p is None:
                continue
            X, _, _, W, _ = p
            tot = tot + (W * weights[j] * ce(nets[j](X), ys[j], reduction="none")).sum()
        return tot
    best = None
    for _ in fit_loop(torch, nets.parameters(), loss, c["lr"]):
        best = deepcopy(nets.state_dict())
    if best is not None:
        nets.load_state_dict(best)
    nets.eval()

    def f(j, S, acts=None):
        with torch.no_grad():
            return GRID[nets[int(j)](torch.tensor(np.asarray(S), dtype=torch.float32)).argmax(1).numpy()]
    return f
