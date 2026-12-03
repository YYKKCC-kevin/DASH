#!/usr/bin/env python3
"""Critic stage of the critic ablation: standardized targets, held-out early stopping and fitted Q iteration.

The new_* functions are the ones used in the paper.  Fitter55 overrides critic() only; the policy stage is unchanged."""
from copy import deepcopy

import numpy as np

import cv_fitters
import fitters as tl

GAMMA, GRID_K = 0.9, 41


def split_subjects(sub, frac=0.2, seed=5501):
    """55b: held-out subjects for early stopping (by subject, fixed seed)."""
    pids = sorted(sub.keys())
    perm = np.random.RandomState(seed).permutation(len(pids))
    nv = max(1, int(round(frac * len(pids))))
    val = {pids[i] for i in perm[:nv]}
    return [p for p in pids if p not in val], [p for p in pids if p in val]


def td_rows(sub):
    """Rows in the order of mm.build_main_td_from_reward_model (pid, then window), with pid, window and window length."""
    S, A, Sp, Done, P, J, T = [], [], [], [], [], [], []
    for pid in sub.keys():
        for j, e in enumerate(sub[pid]):
            a = np.asarray(e["drug_dosage"], float)
            s = np.asarray(e["state"], float)[:len(a)]
            k = len(a)
            S.append(s); A.append(a); Sp.append(np.vstack([s[1:], s[-1:]]))
            d = np.zeros(k, bool); d[-1] = True; Done.append(d)
            P.append(np.full(k, pid)); J.append(np.full(k, j)); T.append(np.full(k, k))
    return dict(S=np.vstack(S), A=np.concatenate(A), Sp=np.vstack(Sp), Done=np.concatenate(Done),
                pid=np.concatenate(P), j=np.concatenate(J), T=np.concatenate(T))


def _t(torch, x, dtype=None):
    return torch.tensor(np.asarray(x), dtype=dtype or torch.float32)


# ---------------------------------------------------------------- stage 1: reward net
def make_rnet(mm, torch, arch="perj", hidden=(8, 8)):
    """55f: 'perj' = mm.RewardNet (one MLP per window index); 'shared' = one MLP on (s, a, one-hot window index)."""
    if arch == "perj":
        return mm.RewardNet(tl.WINDOW_NUM, tl.DIM, hidden=hidden)
    nn = torch.nn

    class SharedRewardNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers, last = [], tl.DIM + 1 + tl.WINDOW_NUM
            for h in hidden:
                layers += [nn.Linear(last, h), nn.ReLU()]
                last = h
            self.net = nn.Sequential(*layers, nn.Linear(last, 1))

        def forward(self, j, S, A):
            oh = torch.zeros(len(A), tl.WINDOW_NUM); oh[:, int(j)] = 1.0
            return self.net(torch.cat([S, A.reshape(-1, 1), oh], 1)).squeeze(-1)
    return SharedRewardNet()


def new_reward(mm, torch, sub, lr, max_ep=3000, patience=50, arch="perj", hidden=(8, 8), n_init=1):
    """55h: n_init restarts (torch seeds 55000 + r), the lowest held-out loss kept."""
    if n_init > 1:
        runs = []
        for r in range(n_init):
            torch.manual_seed(55000 + r)
            runs.append(new_reward(mm, torch, sub, lr, max_ep, patience, arch, hidden, 1))
        k = int(np.argmin([inf["val_loss"] for _, inf in runs]))
        fn, info = runs[k]
        info = dict(info, restart=k, restarts=[dict(r=r, r2_val=inf["r2_val"], val_loss=inf["val_loss"], epochs=inf["epochs"])
                                               for r, (_, inf) in enumerate(runs)])
        return fn, info
    """55b F-scale + F-length + F-loss: window sums standardized, MSE, early stopping on held-out subjects.
    Returns (rhat_fn(rows) -> step rewards in original units, info)."""
    fit_p, val_p = split_subjects(sub)

    def packs(pids):
        d = {p: sub[p] for p in pids}
        return [mm.pack_reward_supervision(d, j, "cpu") for j in range(tl.WINDOW_NUM)]
    Pf, Pv = packs(fit_p), packs(val_p)
    Rf = torch.cat([pk[3] for pk in Pf if pk is not None])
    m, sd = float(Rf.mean()), float(Rf.std())
    rnet = make_rnet(mm, torch, arch, hidden)
    opt = torch.optim.Adam(rnet.parameters(), lr=lr, weight_decay=1e-4)

    def loss(pks):
        tot, n = 0.0, 0
        for j, pk in enumerate(pks):
            if pk is None:
                continue
            S, A, ep, Rw = pk
            T = torch.bincount(ep, minlength=len(Rw)).float()
            s = torch.zeros(len(Rw)).index_add_(0, ep, rnet(j, S, A))
            tot = tot + ((s - (Rw - m) / sd) ** 2).sum(); n += len(Rw)
        return tot / n
    best, wait, state, used = float("inf"), 0, None, 0
    for ep in range(1, max_ep + 1):
        opt.zero_grad(set_to_none=True)
        lf = loss(Pf); lf.backward(); opt.step()
        with torch.no_grad():
            lv = float(loss(Pv))
        used = ep
        if lv < best - 1e-7:
            best, wait, state = lv, 0, deepcopy(rnet.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    rnet.load_state_dict(state)
    rnet.eval()

    def r2(pks):                      # R^2 of window sums (original units)
        ys, ps = [], []
        with torch.no_grad():
            for j, pk in enumerate(pks):
                if pk is None:
                    continue
                S, A, ep, Rw = pk
                s = torch.zeros(len(Rw)).index_add_(0, ep, rnet(j, S, A))
                ys.append(Rw.numpy()); ps.append((sd * s + m).numpy())
        y, p = np.concatenate(ys), np.concatenate(ps)
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    def rhat(rows):
        out = np.empty(len(rows["A"]))
        with torch.no_grad():
            for j in np.unique(rows["j"]):
                ix = rows["j"] == j
                z = rnet(int(j), _t(torch, rows["S"][ix]), _t(torch, rows["A"][ix])).numpy()
                out[ix] = sd * z + m / rows["T"][ix]
        return out
    return rhat, dict(epochs=used, r2_val=r2(Pv), r2_fit=r2(Pf), mean=m, sd=sd, val_loss=best, restarts=[])


def old_reward(mm, torch, sub, lr):
    """The original stage 1 (mm.train_reward_model as called by tl.Fitter.critic), with R^2 on the training windows."""
    rnet = mm.train_reward_model(sub, tl.WINDOW_NUM, tl.DIM, "cpu", hidden=(8, 8), lr=lr, weight_decay=1e-4, epochs=300,
                                 print_every=10, patience=10, min_delta=1e-8, verbose=False)
    rnet.eval()
    ys, ps, big = [], [], []
    with torch.no_grad():
        for j in range(tl.WINDOW_NUM):
            pk = mm.pack_reward_supervision(sub, j, "cpu")
            if pk is None:
                continue
            S, A, ep, Rw = pk
            s = torch.zeros(len(Rw)).index_add_(0, ep, rnet(j, S, A))
            ys.append(Rw.numpy()); ps.append(s.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)

    def rhat(rows):
        out = np.empty(len(rows["A"]))
        with torch.no_grad():
            for j in np.unique(rows["j"]):
                ix = rows["j"] == j
                out[ix] = rnet(int(j), _t(torch, rows["S"][ix]), _t(torch, rows["A"][ix])).numpy()
        return out
    return rnet, rhat, dict(r2_fit=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                            share_abs_resid_gt1=float(np.mean(np.abs(y - p) > 1)), mean_resid=float(np.mean(y - p)))


# ---------------------------------------------------------------- stage 2: critic
class Scaled:
    """Q in original units = scale * net(s, a); callable like a QwNet."""

    def __init__(self, net, scale):
        self.net, self.scale = net, scale

    def __call__(self, S, A):
        return self.scale * self.net(S, A)

    def eval(self):
        self.net.eval(); return self


def old_critic(mm, torch, qw_net, rows, rhat, lr):
    """Replica of the tl.Fitter.critic loop (semi-gradient TD, Huber delta 1, 300 steps, patience 10)."""
    huber = torch.nn.SmoothL1Loss(reduction="mean")
    opt = torch.optim.Adam(qw_net.parameters(), lr=lr, weight_decay=1e-4)
    S, A, Sp, R = _t(torch, rows["S"]), _t(torch, rows["A"]), _t(torch, rows["Sp"]), _t(torch, rhat)
    Done = torch.tensor(rows["Done"])
    best, wait, state, used = float("inf"), 0, None, 0
    for ep in range(1, 301):
        opt.zero_grad(set_to_none=True)
        q = qw_net(S, A)
        with torch.no_grad():
            tgt = R + GAMMA * mm.max_over_actions_grid(qw_net, Sp, tl.UPPER, GRID_K, 8192) * (~Done)
        loss = huber(q, tgt); loss.backward(); opt.step()
        used = ep
        cur = float(loss.detach())
        if cur < best - 1e-8:
            best, wait, state = cur, 0, deepcopy(qw_net.state_dict())
        else:
            wait += 1
            if wait >= 10:
                break
    if state is not None:
        qw_net.load_state_dict(state)
    qw_net.eval()
    return qw_net, dict(steps=used, bellman_ratio=bellman_ratio(mm, torch, qw_net, rows, rhat, np.ones(len(rhat), bool)))


def bellman_ratio(mm, torch, q, rows, rhat, mask):
    """Mean squared Bellman residual of q against its own targets on the rows in mask, over the targets' variance."""
    with torch.no_grad():
        S, A, Sp = _t(torch, rows["S"][mask]), _t(torch, rows["A"][mask]), _t(torch, rows["Sp"][mask])
        Done = torch.tensor(rows["Done"][mask])
        tgt = _t(torch, rhat[mask]) + GAMMA * mm.max_over_actions_grid(q, Sp, tl.UPPER, GRID_K, 8192) * (~Done)
        res = q(S, A) - tgt
    t = tgt.numpy()
    return float((res.numpy() ** 2).mean() / t.var())


def new_critic(mm, torch, qw_net, rows, rhat, lr, K=10, max_ep=1000, patience=30):
    """55b F-FQI: K rounds; frozen targets r_hat + .9 max_G Q_{k-1}(s', .); MSE on r_hat / sd(r_hat); warm start;
    early stopping on held-out subjects (same subject split as the reward stage)."""
    sub_p = np.unique(rows["pid"])
    fit_p, val_p = split_subjects({p: None for p in sub_p})
    vmask = np.isin(rows["pid"], val_p)
    sc = float(np.std(rhat))
    S, A, Sp = _t(torch, rows["S"]), _t(torch, rows["A"]), _t(torch, rows["Sp"])
    Done = torch.tensor(rows["Done"])
    Rt = _t(torch, rhat / sc)
    fm, vm = torch.tensor(~vmask), torch.tensor(vmask)
    opt = torch.optim.Adam(qw_net.parameters(), lr=lr, weight_decay=1e-4)
    prev, hist = None, []
    for k in range(K):
        with torch.no_grad():
            tgt = Rt.clone() if prev is None else Rt + GAMMA * mm.max_over_actions_grid(prev, Sp, tl.UPPER, GRID_K, 8192) * (~Done)
        best, wait, state, used = float("inf"), 0, deepcopy(qw_net.state_dict()), 0
        for ep in range(1, max_ep + 1):
            opt.zero_grad(set_to_none=True)
            q = qw_net(S, A)
            lf = ((q[fm] - tgt[fm]) ** 2).mean(); lf.backward(); opt.step()
            with torch.no_grad():
                lv = float(((qw_net(S, A)[vm] - tgt[vm]) ** 2).mean())
            used = ep
            if lv < best - 1e-7:
                best, wait, state = lv, 0, deepcopy(qw_net.state_dict())
            else:
                wait += 1
                if wait >= patience:
                    break
        qw_net.load_state_dict(state)
        with torch.no_grad():
            chg = float((qw_net(S, A) - prev(S, A)).abs().mean()) if prev is not None else float("nan")
        hist.append(dict(k=k, epochs=used, val_mse_over_var=best / float(tgt[vm].var()), mean_abs_change=chg))
        prev = deepcopy(qw_net); prev.eval()
    qw_net.eval()
    # 55g O2(b): observable baseline, a gradient-boosting regression of the final-round targets on (s, a)
    from sklearn.ensemble import HistGradientBoostingRegressor
    Z = np.column_stack([rows["S"], rows["A"]])
    y = tgt.numpy()
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Z[~vmask], y[~vmask])
    gb_mse = float(((gb.predict(Z[vmask]) - y[vmask]) ** 2).mean())
    q = Scaled(qw_net, sc)
    return q, dict(scale=sc, rounds=hist, bellman_ratio_val=bellman_ratio(mm, torch, q, rows, rhat, vmask),
                   O2a_round0=hist[0]["val_mse_over_var"], O2b_mse_over_gbm=best / gb_mse)


# ---------------------------------------------------------------- Fitter
def adv_caches(mm, torch, sub, q):
    """Per-window caches (X, A, R2, W, adv) exactly as tl.Fitter.critic builds them."""
    caches = mm.pack_aux_rewards_for_dc_with_next_patient_loss(sub, tl.WINDOW_NUM, device="cpu")
    pre = []
    with torch.no_grad():
        for pack in caches:
            if pack is None:
                pre.append(None); continue
            X, A, R2, Sp, W = pack
            adv = GAMMA * mm.q_pos(mm.max_over_actions_grid(q, Sp, tl.UPPER, GRID_K, 8192)) - mm.q_pos(q(X, A))
            pre.append((X, A, R2, W, adv))
    return pre


class Fitter55(cv_fitters.AuxFitter):
    """cv_fitters.AuxFitter with the critic stage above (mode 'new', used in the paper) or that of fitters.Fitter (mode 'old')."""

    mode = "new"
    rkw = {}                                   # 55f: reward-net options for mode 'new' (arch, hidden)
    qkw = {}                                   # critic options (hidden)

    def critic(self, lr_q, depth_for_rng=0):
        key = (lr_q, depth_for_rng, self.mode, str(self.rkw), str(self.qkw))
        if key in self.crit_cache:
            return self.crit_cache[key]
        mm, torch = self.mm, self.torch
        mm.set_global_seed(self.seed, deterministic=False)
        _ = mm.WindowedDoseNet(tl.WINDOW_NUM, tl.DIM, hidden=tl.DEPTHS[depth_for_rng], dmax=tl.UPPER, link="sigmoid")
        qw_net = mm.QwNet(tl.DIM, hidden=self.qkw.get("hidden", (16, 16)))
        rows = td_rows(self.sub)
        if self.mode == "old":
            _, rhat_fn, ri = old_reward(mm, torch, self.sub, lr_q)
            rh = rhat_fn(rows)
            q, ci = old_critic(mm, torch, qw_net, rows, rh, lr_q)
        else:
            rhat_fn, ri = new_reward(mm, torch, self.sub, lr_q, **self.rkw)
            rh = rhat_fn(rows)
            q, ci = new_critic(mm, torch, qw_net, rows, rh, lr_q)
        pre = adv_caches(mm, torch, self.sub, q)
        self.diag55 = getattr(self, "diag55", {})
        self.diag55[key] = dict(reward=ri, critic=ci, rows=rows, rhat=rh, q=q)
        self.crit_cache[key] = pre
        return pre
