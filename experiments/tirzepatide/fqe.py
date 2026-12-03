#!/usr/bin/env python3
"""Fitted-Q evaluation of randomized dose policies: FQE-gbm (gradient-boosted trees) and FQE-lin (ridge regression)."""
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_state22 as r17  # noqa: E402

r13, r12, r11, rcr, cp = r17.r13, r17.r12, r17.r11, r17.rcr, r17.cp
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

CODES = np.arange(6, dtype=np.float32)
QKINDS = ('gbm', 'lin')
NAMES = {'rewards_2waynew': 'DASH', 'rewards_est': 'DWL', 'aux_only': 'Aux', 'rewards_svr': 'SVR',
         'grid_sowl': 'Grid', 'broadcast_qreg': 'BQ'}
TOL = 1e-9


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- verbatim from s11_sim_calib.py ----------------------
def pik(pred):
    """pi_K(a | s) for a = 0..5 (b = 1 triangular kernel at clip(pred)); the observed column reproduces Data.val_score."""
    p = np.clip(pred, 0, 5)
    return np.maximum(1 - np.abs(CODES[None, :] - p[:, None]), 0)


def qfeat(kind, z, a, k):
    if kind == 'gbm':
        return np.column_stack([z, a, k])
    ea, ek = np.eye(6)[a], np.eye(4)[np.minimum(k, 3)]
    n = len(z)
    return np.column_stack([z, ea, (ea[:, :, None] * z[:, None, :]).reshape(n, -1), ek,
                            (ea[:, :, None] * ek[:, None, :]).reshape(n, -1)])


def qmodel(kind):
    if kind == 'lin':
        return RidgeCV(alphas=np.logspace(-2, 3, 11))
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=200, min_samples_leaf=20,
                                         l2_regularization=1., random_state=0)


def qall(model, kind, z, k):
    n = len(z)
    X = np.vstack([qfeat(kind, z, np.full(n, a), k) for a in range(6)])
    return model.predict(X).reshape(6, n).T


def fqe_fit(kind, ep, z, piM):
    """Backward sweeps m = 0..K on rows with k <= m; target R at k = 0, else sum_a pi_K(a|s') Q_prev(s', a, k-1)."""
    y = np.where(ep.k == 0, ep.rlast, np.nan)
    model = None
    for m in range(int(ep.k.max()) + 1):
        if m:
            rows = np.flatnonzero((ep.k >= 1) & (ep.k <= m))
            nx = rows + 1                                  # next step of the same window (k >= 1)
            y[rows] = (piM[nx] * qall(model, kind, z[nx], ep.k[nx])).sum(1)
        sel = ep.k <= m
        X = qfeat(kind, z[sel], ep.lv[sel], ep.k[sel])
        try:
            model = qmodel(kind).fit(X, y[sel])
        except np.linalg.LinAlgError:
            if kind != 'lin':
                raise
            LIN_EIGEN_FALLBACK[0] += 1
            model = RidgeCV(alphas=np.logspace(-2, 3, 11), gcv_mode='eigen').fit(X, y[sel])
    return model


LIN_EIGEN_FALLBACK = [0]
# ----------------------------------------------------------------------------------------------------------------------


class Ep:
    """Step rows of build_ope_step_dataframe as episodes (windows); k = steps remaining after this one."""

    def __init__(self, df, cols):
        g = df.groupby(['patient_id', 'window_id'], sort=False)
        T = g.step_id.transform('size').to_numpy()
        self.t = df.step_id.to_numpy()
        assert (self.t == g.cumcount().to_numpy()).all(), 'steps must be consecutive and ordered within a window'
        self.k = T - 1 - self.t
        self.lv = df.action_code.to_numpy().astype(int)
        self.rlast = df.primary_reward.to_numpy(float)
        self.z = df[cols].to_numpy(float)
        self.first = np.flatnonzero(self.t == 0)
        self.nw = len(self.first)


def td_terms(model, kind, ep, piM):
    Q = qall(model, kind, ep.z, ep.k)
    qobs = Q[np.arange(len(ep.lv)), ep.lv]
    V = (piM * Q).sum(1)
    y = np.where(ep.k == 0, ep.rlast, np.nan)
    nb = np.flatnonzero(ep.k >= 1)
    y[nb] = V[nb + 1]                                      # next row has k - 1
    d2 = (y - qobs) ** 2
    k0 = ep.k == 0
    return dict(V=float(V[ep.first].mean()), td=float(d2.mean()), td_k0=float(d2[k0].mean()),
                td_k1=float(d2[~k0].mean()) if (~k0).any() else float('nan'),
                factual=float(((ep.rlast - qobs) ** 2).mean()))
