#!/usr/bin/env python3
"""Cross-validation versions of the simulation fitters: tuning on the window criterion, then a refit on all training subjects.

AUX-IDR is replayed step by step so that one run gives the fit at the stopping epoch ("orig") and the fit at the lowest
training loss ("fix", used in the paper).  Imported by the run scripts."""
from copy import deepcopy
import sys

import numpy as np
from sklearn.model_selection import KFold

import fitters as tl

ALPHAS = (0.0, 1.0, 5.0, 25.0, 100.0, 400.0)
LRQ = (1e-3, 5e-3)
FOLDS = 5
NOISE_STREAM = 42


def add_noise(data, seed, sigma):
    """value_diff += N(0, sigma^2), one draw per window, subject and window order, own stream."""
    if sigma == 0:
        return
    rng = np.random.default_rng([seed, NOISE_STREAM])
    for pid in sorted(data):
        for e in data[pid]:
            e["value_diff"] = float(e["value_diff"]) + float(rng.normal(0.0, sigma))


def setup(mm, N, seed, rho, sigma):
    D = tl.make_data(mm, "Linear", N, seed, rho)
    tl.strip_step_rewards(D["data"])
    add_noise(D["data"], seed, sigma)
    tr = list(D["tr"])
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    D["splits"] = [([tr[i] for i in f], [tr[i] for i in v]) for f, v in kf.split(tr)]
    return D


class AuxFitter(tl.Fitter):
    """fitters.Fitter plus the step-by-step AUX replay."""

    def aux_cache(self):
        if not hasattr(self, "_aux_cache"):
            self._aux_cache = self.mm.pack_aux_rewards_for_patient_loss(self.sub, tl.WINDOW_NUM, self.dev, reward_choose="aux")
        return self._aux_cache

    def aux_two(self, c):
        """Returns (orig, fix): the stopping-epoch and the lowest-loss-epoch policies of one train_dc_aux_only run."""
        mm, torch = self.mm, self.torch
        mm.set_global_seed(self.seed, deterministic=False)
        policy = mm.WindowedDoseNet(tl.WINDOW_NUM, tl.DIM, hidden=tl.DEPTHS[c["depth"]], dmax=tl.UPPER, link=c["link"]).to(self.dev)
        policy.load_state_dict(self.init[c["depth"]], strict=False)
        opt = torch.optim.Adam(policy.parameters(), lr=c["lr"], weight_decay=1e-4)
        caches, phi = self.aux_cache(), self.phi_n * c["bw"]
        best, wait, best_state = float("inf"), 0, None
        for _ in range(500):
            opt.zero_grad(set_to_none=True)
            tot = torch.tensor(0.0, device=self.dev)
            for j, pack in enumerate(caches):
                if pack is None:
                    continue
                X, A, R2, W = pack
                tot += (W * R2 * mm.smooth_bartlett_loss(A, policy(j, X), phi, eta=mm.SMOOTH_BARTLETT_ETA)).sum()
            tot.backward()
            opt.step()
            cur = float(tot.detach().cpu())
            if cur < best - 1e-8:
                best, wait, best_state = cur, 0, deepcopy(policy.state_dict())
            else:
                wait += 1
                if wait >= 15:
                    break
        orig = deepcopy(policy)
        if best_state is not None:
            policy.load_state_dict(best_state)
        return orig, policy


def choose(fold_scores, ids):
    cv = {i: float(np.mean([f[i] for f in fold_scores])) for i in ids}
    chosen, none_finite = tl.pick(cv, ids)
    return cv, chosen, none_finite, int(sum(not np.isfinite(v) for v in cv.values()))
