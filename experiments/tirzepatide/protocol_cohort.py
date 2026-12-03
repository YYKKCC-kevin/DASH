#!/usr/bin/env python3
"""Cohort alignment check and composite auxiliary reward; extends protocol_base.py.

A patient is kept when, in every window, the state and dose sequences have the same length and every state, dose and
window reward is finite.  Auxiliary rewards may be missing."""
from copy import deepcopy
from pathlib import Path
import sys
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import protocol_base as rcr  # noqa: E402  (also puts src/real_data on sys.path)
import reward_preprocessing as cp  # noqa: E402

DATA = REPO / "data/real_data/real_data_reclean_20261110.pkl"
DATA_SHA = "1ff1804944f99cda16dab55d2287c2324334b22681583dd049d4ef066b2cd95e"


def aligned_cohort_r10(raw):
    """As reward_preprocessing.aligned_cohort, but aux channels may be NaN."""
    retained, reasons = {}, {}
    for pid, windows in raw.items():
        failures = set()
        for w in windows:
            states, actions = w.get("state", []), w.get("drug_dosage", [])
            n = len(states)
            if n == 0:
                failures.add("empty_window")
            if any(np.asarray(row).size != 7 for row in states):
                failures.add("state_dimension")
            if len(actions) != n:
                failures.add("state_action_length")
            if any(len(w.get(k, [])) != n for k in cp.AUX_KEYS):
                failures.add("state_auxiliary_length")
            values = [w.get("value_diff", np.nan), *actions]
            values += [v for row in states for v in np.asarray(row).ravel()]
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                failures.add("nonfinite_primary_action_state")
        if failures:
            for reason in failures:
                reasons[reason] = reasons.get(reason, 0) + 1
        else:
            retained[pid] = windows
    return retained, {"input_patients": len(raw), "input_windows": sum(map(len, raw.values())),
        "retained_patients": len(retained), "retained_windows": sum(map(len, retained.values())),
        "retained_steps": sum(len(w["state"]) for ws in retained.values() for w in ws),
        "excluded_alignment_patients": len(raw) - len(retained),
        "nonexclusive_exclusion_reasons": reasons}


def _scores(x, lo, span):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows are expected here
        return np.nanmean((x - lo) / span, axis=1)


def fit_preprocessor_r10(training):
    x = np.vstack([cp.auxiliary_matrix(w) for ws in training.values() for w in ws])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
    if not np.isfinite(lo).all():
        raise ValueError("An auxiliary channel has no finite training observations")
    span = np.where(hi > lo, hi - lo, 1.0)
    score = _scores(x, lo, span)
    fill = float(np.nanmedian(score))
    n_missing = int((~np.isfinite(score)).sum())
    score = np.where(np.isfinite(score), score, fill)
    primary = np.asarray([float(w["value_diff"]) for ws in training.values() for w in ws])
    if not np.isfinite(primary).all():
        raise ValueError("Missing primary reward in training data")
    return {"aux_min": lo.tolist(), "aux_max": hi.tolist(), "aux_range": span.tolist(),
            "primary_shift": float(max(0., -primary.min()) + 1e-6),
            "aux_shift": float(max(0., -score.min()) + 1e-6), "factor": 10.0,
            "score_fill_median": fill, "n_fit_steps": len(score), "n_fit_steps_no_aux": n_missing,
            "n_fit_patients": len(training), "n_fit_windows": len(primary)}


def transform_data_r10(data, fitted):
    lo, span = np.asarray(fitted["aux_min"]), np.asarray(fitted["aux_range"])
    result = {}
    for pid, windows in data.items():
        result[pid] = []
        for w in windows:
            score = _scores(cp.auxiliary_matrix(w), lo, span)
            score = np.where(np.isfinite(score), score, fitted["score_fill_median"])
            result[pid].append({"state": deepcopy(w["state"]),
                "drug_dosage": [float(a) - 1. for a in w["drug_dosage"]],
                "value_diff": (float(w["value_diff"]) + fitted["primary_shift"]) * fitted["factor"],
                "reward2": (score + fitted["aux_shift"]) * fitted["factor"]})
    return result


# run_seed looks these names up in its own module globals.
rcr.fit_preprocessor = fit_preprocessor_r10
rcr.transform_data = transform_data_r10

# The learners keep one model per window index and run_seed passes window_num=2.
# Each patient keeps its first MAX_WINDOWS windows (chronological, as stored in dict_all).
MAX_WINDOWS = 2
