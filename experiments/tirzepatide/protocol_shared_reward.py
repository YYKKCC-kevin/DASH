#!/usr/bin/env python3
"""Reward network of DASH-IDR shared across windows, with no cap on the number of windows; extends protocol_cohort.py."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_cohort as rre  # noqa: E402  (installs R10's fit_preprocessor / transform_data in rcr)

rcr, cp = rre.rcr, rre.cp
import modeling_methods as mm  # noqa: E402  (same module object the learners use)

torch, nn = rcr.torch, rcr.torch.nn
WINDOW_NUM = 4
PER_POSITION = {"rewards_2waynew", "rewards_est", "aux_only", "rewards_svr"}


# ---------- W1: window_num ----------
def train_positions(train):
    """Positions a per-window learner can fit: the most windows any training patient has."""
    return min(WINDOW_NUM, max(len(ws) for ws in train.values()))


_train_rs = rcr.original.train_reward_shaping_predictions
_train_other = rcr.trials.train_predict_method


def train_rs_r11(train, test, _window_num, seed, device):
    return _train_rs(train, test, train_positions(train), seed, device)


def train_other_r11(method, train, val, test, _window_num, seed, device):
    window_num = train_positions(train) if method in PER_POSITION else WINDOW_NUM
    return _train_other(method, train, val, test, window_num, seed, device)


# ---------- W2: shared reward network ----------
class SharedRewardNet(nn.Module):
    """One r(s, a) for every window position; forward keeps RewardNet's (j, S, A) signature."""

    def __init__(self, state_dim, hidden=(64, 64)):
        super().__init__()
        layers, last = [], state_dim + 1
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
            last = h
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, j, S, A):
        if A.ndim == 1:
            A = A.unsqueeze(-1)
        return self.net(torch.cat([S, A], dim=1)).squeeze(-1)


def pack_all_episodes(data, device):
    S, A, ep, R = [], [], [], []
    for pid in data:
        for w in data[pid]:
            a = np.asarray(w["drug_dosage"], dtype=float)
            S.append(np.asarray(w["state"], dtype=float))
            A.append(a)
            ep.append(np.full(len(a), len(R), dtype=np.int64))
            R.append(float(np.asarray(w["value_diff"])))
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
    return (t(np.vstack(S), torch.float32), t(np.concatenate(A), torch.float32),
            t(np.concatenate(ep), torch.long), t(R, torch.float32))


def train_reward_model_shared(data, window_num, state_dim, device, hidden=(8, 8), lr=1e-3, weight_decay=1e-4,
                              epochs=200, print_every=20, patience=15, min_delta=1e-6, verbose=False,
                              validation_ratio=0.0, validation_seed=None):
    """mm.train_reward_model with one network and the loss pooled over all episodes (no validation split,
    as in every call made by train_dc_with_aux_fast3)."""
    assert not validation_ratio, "R11 keeps fast3's call, which has no validation split"
    rnet = SharedRewardNet(state_dim, hidden=hidden).to(device)
    opt = torch.optim.Adam(rnet.parameters(), lr=lr, weight_decay=weight_decay)
    huber = nn.SmoothL1Loss(reduction="mean")
    S, A, ep_ids, R = pack_all_episodes(data, device)
    best, wait, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        summed = torch.zeros(R.shape[0], dtype=torch.float32, device=device)
        summed.index_add_(0, ep_ids, rnet(0, S, A))
        loss = huber(summed, R)
        loss.backward()
        opt.step()
        cur = float(loss.detach().cpu())
        if cur < best - min_delta:
            best, wait, best_state = cur, 0, deepcopy(rnet.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        rnet.load_state_dict(best_state)
    return rnet


# ---------- W3: drop steps without aux ----------
def drop_no_aux_steps(raw):
    out, audit = {}, Counter()
    for pid, windows in raw.items():
        out[pid] = []
        for w in windows:
            keep = np.isfinite(cp.auxiliary_matrix(w)).any(axis=1)
            audit["steps_in"] += len(keep)
            if keep.all() or not keep.any():
                audit["windows_no_aux_kept_whole"] += int(not keep.any())
                audit["steps_no_aux_kept"] += int((~keep).sum())
                out[pid].append(w)
                continue
            idx = np.flatnonzero(keep)
            new = dict(w)
            for k in ("state", "drug_dosage", *cp.AUX_KEYS):
                new[k] = [w[k][i] for i in idx]
            out[pid].append(new)
            audit["steps_dropped"] += int((~keep).sum())
            audit["windows_with_steps_dropped"] += 1
        assert all(len(w["state"]) for w in out[pid])
    audit["steps_out"] = audit["steps_in"] - audit["steps_dropped"]
    return out, dict(audit)


def install():
    rcr.original.train_reward_shaping_predictions = train_rs_r11
    rcr.trials.train_predict_method = train_other_r11
    mm.train_reward_model = train_reward_model_shared
