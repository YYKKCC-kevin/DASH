#!/usr/bin/env python3
"""Data preparation, window-level criterion and training loops for DWL-IDR, AUX-IDR and DASH-IDR in the simulation.

strip_step_rewards keeps only what a learner may read: states, doses, auxiliary step rewards and the window primary
reward.  The window criterion is sum_ij w_ij R_ij / sum_ij w_ij with Bartlett-kernel weights (Web Appendix on tuning).
Imported by the run scripts."""
from copy import deepcopy
import sys

import numpy as np
from sklearn.model_selection import train_test_split

WINDOW_NUM, DIM, CREW, LOWER, UPPER, SIGMA = 5, 8, 20., 0., 5., 1.
DEPTHS = {0: (), 1: (16,), 2: (16, 16)}
HS = (0.15, 0.3, 0.6)
GRID = dict(link=("sigmoid", "clip"), depth=(0, 1), lr=(1e-3, 5e-3, 2e-2), bw=(0.5, 1.0, 2.0))
DASH_EXTRA = dict(alpha=(0.0, 1.0, 5.0, 25.0), lr_q=(1e-3, 5e-3))


def cid(c):
    return "|".join(f"{k}={c[k]:g}" if not isinstance(c[k], str) else f"{k}={c[k]}" for k in sorted(c))


def make_data(mm, setting, N, seed, rho):
    linear = setting == "Linear"
    np.random.seed(seed)
    mm.set_global_seed(seed, deterministic=False)
    phi_n = mm.phi_rule(N)
    Beta = np.zeros((WINDOW_NUM, DIM))
    Beta2 = np.zeros((WINDOW_NUM, DIM))
    Beta[:, 0:5] = np.random.uniform(-1, 1, (WINDOW_NUM, 5))
    Beta2[:, 0:5] = np.random.uniform(-1, 1, (WINDOW_NUM, 5))
    data, Beta, Beta2, true_w = mm.get_data(N, DIM, seed, Beta, Beta2, window_num=WINDOW_NUM, c=CREW, overlap=rho,
                                            setting="hete", linear=linear)
    ids = list(data.keys())
    tr, te = train_test_split(ids, test_size=.2, random_state=seed)
    return dict(data=data, Beta=Beta, tr=tr, te=te, phi_n=phi_n, linear=linear)


class Evaluator:
    """policy_depth.evaluate with d* precomputed and the policy called once per window."""

    def __init__(self, mm, test, Beta, rho, linear):
        self.mm, self.Beta = mm, Beta
        self.pids = list(test)
        self.S, self.D, self.idx = {}, {}, {}
        for j in range(WINDOW_NUM):
            Ss, Ds, idx = [], [], []
            for pi, pid in enumerate(self.pids):
                if len(test[pid]) <= j:
                    continue
                S = np.asarray(test[pid][j]["state"])
                T = len(test[pid][j]["drug_dosage"])
                d_o = np.clip(np.array([mm.idr(S[k], aux=False, test=True, overlap=rho, linear=linear) for k in range(T)],
                                       dtype=float), LOWER, UPPER)
                Ss.append(S[:T]); Ds.append(d_o); idx.append(np.full(T, pi))
            if Ss:                               # patients have 1-5 windows; a small test set may miss window j
                self.S[j], self.D[j], self.idx[j] = np.vstack(Ss), np.concatenate(Ds), np.concatenate(idx)

    def __call__(self, dose_fn):
        mm = self.mm
        tot = np.zeros(len(self.pids)); nwin = np.zeros(len(self.pids))
        dev = []
        for j in self.S:
            a = np.clip(dose_fn(j, self.S[j]), LOWER, UPPER)
            r = np.array([mm.get_reward(self.Beta[j, :], s, float(ak), float(dk), SIGMA, LOWER, UPPER, c=CREW, test=True)
                          for s, ak, dk in zip(self.S[j], a, self.D[j])])
            np.add.at(tot, self.idx[j], r)
            nwin[np.unique(self.idx[j])] += 1
            dev.append(np.abs(a - self.D[j]))
        return float(np.mean(tot / nwin)), float(np.mean(np.concatenate(dev)))


# ---- window-level criterion (paper eq. validation_score, no density); no per-step primary reward ----
OBSERVED = ("state", "drug_dosage", "reward2", "value_diff")   # the only per-window fields a learner may read


def strip_step_rewards(data):
    """keep only the observed fields (state, dose, auxiliary step rewards, window primary reward) in every
    window of every subject.  The per-step primary reward and the simulator's optima (d_opt, d_opt_aux) are deleted, so any
    later read raises KeyError."""
    for wins in data.values():
        for e in wins:
            for k in [k for k in e if k not in OBSERVED]:
                del e[k]
    return data


def win_packs(data, ids):
    """per window j, the steps' state and dose, each step's window row, R_ij = value_diff and T_ij.
    Reads state, drug_dosage and value_diff only."""
    out = []
    for j in range(WINDOW_NUM):
        X, A, W, R, T = [], [], [], [], []
        for pid in ids:
            if len(data[pid]) <= j:
                continue
            e = data[pid][j]
            a = np.asarray(e["drug_dosage"], float)
            X.append(np.asarray(e["state"])[:len(a)]); A.append(a); W.append(np.full(len(a), len(R)))
            R.append(float(e["value_diff"])); T.append(float(len(a)))
        out.append((np.vstack(X), np.concatenate(A), np.concatenate(W), np.asarray(R), np.asarray(T)) if X else None)
    return out


def win_crit(dose_fn, packs, phi):
    """sum_ij w_ij R_ij / sum_ij w_ij, w_ij = T_ij^-1 sum_t K_phi(A_ijt - f_j(X_ijt)),
    K_phi(v) = (1 - |v|/phi)_+ / phi (Bartlett).  nan when the denominator is 0."""
    num = den = 0.0
    for j, pk in enumerate(packs):
        if pk is None:
            continue
        X, A, W, R, T = pk
        mu = np.clip(dose_fn(j, X), LOWER, UPPER)
        k = np.clip(1.0 - np.abs(A - mu) / phi, 0.0, None) / phi
        w = np.bincount(W, weights=k, minlength=len(R)) / T
        num += float((w * R).sum()); den += float(w.sum())
    return num / den if den > 0 else float("nan")


def pick(crits, order):
    """Highest finite score, first in `order` on ties; if none is finite, the first in `order`."""
    fin = [k for k in order if np.isfinite(crits[k])]
    if not fin:
        return order[0], True
    return max(fin, key=lambda k: crits[k]), False


def nn_dose(torch, model):
    def f(j, S, acts=None):
        model.eval()
        with torch.no_grad():
            return model(int(j), torch.tensor(np.asarray(S), dtype=torch.float32)).numpy().astype(float)
    return f


class Fitter:
    def __init__(self, mm, torch, sub, phi_n, seed):
        self.mm, self.torch, self.sub, self.phi_n, self.seed = mm, torch, sub, phi_n, seed
        self.dev = mm.pick_device("cpu")
        self.init = {}
        for d, H in DEPTHS.items():
            mm.set_global_seed(0, deterministic=False)
            self.init[d] = deepcopy(mm.WindowedDoseNet(WINDOW_NUM, DIM, hidden=H, dmax=UPPER, link="sigmoid").state_dict())
        self.crit_cache = {}

    def dwl(self, c):
        mm = self.mm
        mm.set_global_seed(self.seed, deterministic=False)
        return mm.dc_algorithm_hete_nn_fast(
            self.sub, phi_n=self.phi_n * c["bw"], lambda_n=0.0, true_theta=None, window_num=WINDOW_NUM, tol=1e-4,
            max_iter=500, lr=c["lr"], link=c["link"], hidden=DEPTHS[c["depth"]], dmax=UPPER, weight_decay=1e-4,
            device=self.dev, max_grad_norm=None, print_every=10, use_compile=False, use_amp=False, patience=5,
            verbose=False, policy_init=self.init[c["depth"]])[0]

    def aux(self, c):
        mm = self.mm
        mm.set_global_seed(self.seed, deterministic=False)
        return mm.train_dc_aux_only(
            self.sub, reward_choose="aux", policy_init=self.init[c["depth"]], window_num=WINDOW_NUM,
            phi_n=self.phi_n * c["bw"], hidden=DEPTHS[c["depth"]], dmax=UPPER, link=c["link"], lr=c["lr"],
            weight_decay=1e-4, epochs=500, device=self.dev, verbose=False, beta_qmask=50., max_grad_norm=None,
            print_every=10, patience=15, min_delta=1e-8, k_pi=1, lambda_distill=0.0)

    # ---- DASH = train_dc_with_aux_fast3, split into a shared critic stage and a per-candidate policy stage ----
    def critic(self, lr_q, depth_for_rng=0):
        """Stages 1-2 of fast3 (reward net, Qw net) + the frozen per-row terms of stage 3."""
        key = (lr_q, depth_for_rng)
        if key in self.crit_cache:
            return self.crit_cache[key]
        mm, torch = self.mm, self.torch
        nn = torch.nn
        mm.set_global_seed(self.seed, deterministic=False)
        state_dim = DIM
        _ = mm.WindowedDoseNet(WINDOW_NUM, state_dim, hidden=DEPTHS[depth_for_rng], dmax=UPPER, link="sigmoid")  # RNG order
        qw_net = mm.QwNet(state_dim, hidden=(16, 16)).to(self.dev)
        opt_q = torch.optim.Adam(qw_net.parameters(), lr=lr_q, weight_decay=1e-4)
        huber = nn.SmoothL1Loss(reduction="mean")
        reward_net = mm.train_reward_model(self.sub, WINDOW_NUM, state_dim, self.dev, hidden=(8, 8), lr=lr_q,
                                           weight_decay=1e-4, epochs=300, print_every=10, patience=10, min_delta=1e-8,
                                           verbose=False)
        reward_net.eval()
        for p in reward_net.parameters():
            p.requires_grad_(False)
        S_w, A_w, Sp_w, Rhat_w, Done_w = mm.build_main_td_from_reward_model(self.sub, reward_net, WINDOW_NUM, self.dev)
        best_q, wait_q, best_q_state = float("inf"), 0, None
        for ep in range(1, 301):
            opt_q.zero_grad(set_to_none=True)
            q_sa = qw_net(S_w, A_w)
            with torch.no_grad():
                q_spmax = mm.max_over_actions_grid(qw_net, Sp_w, UPPER, 41, 8192) * (~Done_w)
                td_q = Rhat_w + 0.9 * q_spmax
            loss_q = huber(q_sa, td_q)
            loss_q.backward()
            opt_q.step()
            cur_q = float(loss_q.detach().cpu())
            if cur_q < best_q - 1e-8:
                best_q, wait_q, best_q_state = cur_q, 0, deepcopy(qw_net.state_dict())
            else:
                wait_q += 1
                if wait_q >= 10:
                    break
        if best_q_state is not None:
            qw_net.load_state_dict(best_q_state)
        qw_net.eval()
        caches = mm.pack_aux_rewards_for_dc_with_next_patient_loss(self.sub, WINDOW_NUM, device=self.dev)
        pre = []
        with torch.no_grad():
            for pack in caches:
                if pack is None:
                    pre.append(None); continue
                X, A, R2, Sp, W = pack
                q_sa = qw_net(X, A)
                q_sp_max = mm.max_over_actions_grid(qw_net, Sp, UPPER, 41, 8192)
                adv = 0.9 * mm.q_pos(q_sp_max) - mm.q_pos(q_sa)
                pre.append((X, A, R2, W, adv))
        self.crit_cache[key] = pre
        return pre

    def dash(self, c, depth_for_rng=0):
        mm, torch = self.mm, self.torch
        pre = self.critic(c["lr_q"], depth_for_rng)
        policy = mm.WindowedDoseNet(WINDOW_NUM, DIM, hidden=DEPTHS[c["depth"]], dmax=UPPER, link=c["link"]).to(self.dev)
        policy.load_state_dict(self.init[c["depth"]], strict=False)
        opt_pi = torch.optim.Adam(policy.parameters(), lr=c["lr"], weight_decay=1e-4)
        phi = self.phi_n * c["bw"]
        r2t = [None if p is None else torch.clamp(p[2] - c["alpha"] * p[4], min=1e-6) for p in pre]
        best_aux, wait_dc, best_pi_state = float("inf"), 0, None
        for ep in range(1, 501):
            opt_pi.zero_grad(set_to_none=True)
            tot = torch.tensor(0.0)
            for j, p in enumerate(pre):
                if p is None:
                    continue
                X, A, _, W, _ = p
                mu = policy(j, X)
                bart = mm.smooth_bartlett_loss(A, mu, phi, eta=mm.SMOOTH_BARTLETT_ETA)
                tot += (W * r2t[j] * bart).sum()
            tot.backward()
            opt_pi.step()
            cur = float(tot.detach().cpu())
            if cur < best_aux - 1e-8:
                best_aux, wait_dc, best_pi_state = cur, 0, deepcopy(policy.state_dict())
            else:
                wait_dc += 1
                if wait_dc >= 15:
                    break
        if best_pi_state is not None:
            policy.load_state_dict(best_pi_state)
        return policy

    def fit(self, method, c):
        return {"DWL": self.dwl, "AUX": self.aux, "DASH": self.dash}[method](c)
