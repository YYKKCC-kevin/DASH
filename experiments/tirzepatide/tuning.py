#!/usr/bin/env python3
"""Tuning of the learners on the validation patients by FQE-gbm: candidate grids and learner calls."""
import contextlib
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fqe as r18  # noqa: E402

r17, r13, r11, rcr = r18.r17, r18.r13, r18.r11, r18.rcr
trials = rcr.trials
import modeling_methods_simu as mms  # noqa: E402  (same module object trials uses)

CPU = rcr.torch.device("cpu")
LAMBDAS = [1., 2., 4., 8., 16., 32., 64., 128.]
PHIS = [.6, 1.2, 2.4]
TAUS = [.5, 1., 2.]
KAPPAS = [-1., 0., 1.]
LSUPS = [0., .1, 1.]
BOOT = [0, 2]
KEY = {"DASH": "rewards_2waynew", "DWL": "rewards_est", "Aux": "aux_only", "Grid": "grid_sowl", "SAL": "grid_sal",
       "BQ": "broadcast_qreg"}
CFG = {"DWL": ("WINDOW_NN_CFG", "phi_n"), "Aux": ("AUX_NN_CFG", "phi_n"), "Grid": ("GRID_SOWL_CFG", "tau_R"),
       "SAL": ("GRID_SAL_CFG", "kappa"), "BQ": ("BROADCAST_QREG_CFG", "lambda_support")}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- Grid-SAL stage weights (14.3) ----------------------
KAPPA = [0.]
_pack_orig = mms._pack_shared_grid_classifier_rows


def stage_alpha(T, kappa):
    e = np.exp(kappa * np.arange(T) / float(T))
    return e / e.sum()


def pack_rows_r20(data, window_num, grid_values, *, baseline_kind, tau_R=1.0):
    """_pack_shared_grid_classifier_rows with alpha_t = exp(kappa t / T) / sum_s exp(kappa s / T) for grid_sal;
    grid_sowl is passed to the original function unchanged."""
    if baseline_kind != "grid_sal":
        return _pack_orig(data, window_num, grid_values, baseline_kind=baseline_kind, tau_R=tau_R)
    weight_map, weight_params = mms._fit_grid_window_weight_map(data, window_num, tau_R=tau_R)
    X_rows, y_rows, w_rows = [], [], []
    for pid, windows in data.items():
        for j, win in enumerate(windows[:window_num]):
            states = np.asarray(win["state"], dtype=float)
            actions = np.asarray(win["drug_dosage"], dtype=float)
            T = min(states.shape[0], len(actions))
            if T <= 0:
                continue
            w_ij = weight_map[(pid, j)]
            grid_idx = mms.action_to_grid_index(actions[:T], grid_values).reshape(-1)
            alpha = stage_alpha(T, KAPPA[0])
            for t in range(T):
                X_rows.append(mms.append_window_step_features(states[t], j, t, window_num, T))
                y_rows.append(int(grid_idx[t]))
                w_rows.append(float(w_ij * alpha[t]))
    if not X_rows:
        raise ValueError("No training rows available for grid classifier baseline.")
    return (np.vstack(X_rows).astype(np.float32), np.asarray(y_rows, dtype=np.int64),
            np.asarray(w_rows, dtype=np.float32), weight_params)


# ---------------------------------------------------------------- candidates -----------------------------------------
def candidates(name, arm, tau_sowl=None):
    """Grid order of 14.3: b outer (0 then 2), parameter inner ascending."""
    if name == "DASH":
        return [dict(lam=x, b=b) for b in BOOT for x in LAMBDAS]
    if name in ("DWL", "Aux"):
        return [dict(phi=x, b=b) for b in BOOT for x in PHIS]
    if name == "Grid":
        return [dict(tau=x, b=b) for b in BOOT for x in TAUS]
    if name == "SAL":
        return [dict(kappa=x, tau=tau_sowl, b=b) for b in BOOT for x in KAPPAS]
    if name == "BQ":
        return [dict(lsup=x, b=0) for x in LSUPS]
    raise KeyError(name)


def fit_candidate(name, c, arm, seed, train, val, test, log):
    """Reset the live configs to the arm (set_arm), change the tuned entries, train, predict val / test / train."""
    rcr.set_arm(arm)
    method = KEY[name]
    with contextlib.redirect_stdout(log):
        if name == "DASH":
            rcr.original.RS_TARGET_AUGMENTED_FACTOR = c["b"] + 1      # bootstrap argument = factor - 1
            trials.REWARD_SHAPING_CFG["lambda_dc_aux"] = float(c["lam"])
            both, _ = rcr.original.train_reward_shaping_predictions(train, {**val, **test, **train}, 2, seed, CPU)
        else:
            cfg = getattr(trials, CFG[name][0])
            cfg["bootstrap_multiplier"] = int(c["b"])
            if name in ("DWL", "Aux"):
                cfg["phi_n"] = float(c["phi"])
            elif name == "Grid":
                cfg["tau_R"] = float(c["tau"])
            elif name == "SAL":
                cfg["tau_R"] = float(c["tau"])
                KAPPA[0] = float(c["kappa"])
            elif name == "BQ":
                cfg["lambda_support"] = float(c["lsup"])
            pv, both, _ = trials.train_predict_method(method, train, val, {**test, **train}, 2, seed, CPU)
            both = {**both, **pv}
    KAPPA[0] = 0.
    p = {part: {pid: both[pid] for pid in d} for part, d in (("val", val), ("test", test), ("train", train))}
    for part, d in (("val", val), ("test", test), ("train", train)):
        rcr.original.prediction_coverage_check(p[part], d, method)
    return p
