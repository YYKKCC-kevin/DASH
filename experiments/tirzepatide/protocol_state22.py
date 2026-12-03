#!/usr/bin/env python3
"""The 22-column state: missing BMI, weight and eGFR take the training median of the split; extends protocol_aux.py."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_aux as r13  # noqa: E402

r12, r11, rre, rcr, cp = r13.r12, r13.r11, r13.rre, r13.rcr, r13.cp
ST = json.loads((HERE / "data_manifest.json").read_text())["state22"]
DATA17, DATA17_SHA = rre.REPO / ST["output"], ST["output_sha256"]
D = len(ST["state_layout"])                # 22
FILL = ST["fill_cols"]                     # [19, 20, 21]
N_CONT = len(ST["continuous_cols"])        # 11, always the last columns
CELLS17 = {"A": ("G5", None), "B": ("G6", 128.0)}  # cell -> (protocol_aux cell, lambda_dc_aux)

_fit10, _transform10, _standardize = rre.fit_preprocessor_r10, rre.transform_data_r10, rcr.standardize_train_val_test_from_train


def aligned_cohort_r17(raw):
    """aligned_cohort_r10 with a 22-value state; only the S4-S6 columns may be non-finite (filled per split)."""
    keep = [j for j in range(D) if j not in FILL]
    retained, reasons = {}, {}
    for pid, windows in raw.items():
        failures = set()
        for w in windows:
            states, actions = w.get("state", []), w.get("drug_dosage", [])
            n = len(states)
            if n == 0:
                failures.add("empty_window")
            if any(np.asarray(row).size != D for row in states):
                failures.add("state_dimension")
            if len(actions) != n:
                failures.add("state_action_length")
            if any(len(w.get(k, [])) != n for k in cp.AUX_KEYS):
                failures.add("state_auxiliary_length")
            values = [w.get("value_diff", np.nan), *actions]
            values += [v for row in states for v in np.asarray(row, float).ravel()[keep]]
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


def fit_preprocessor_r17(training):
    out = _fit10(training)
    x = np.vstack([np.asarray(w["state"], float) for ws in training.values() for w in ws])
    assert x.shape[1] == D
    out["state_fill_median"] = {str(j): float(np.nanmedian(x[:, j])) for j in FILL}
    out["state_fill_n_observed"] = {str(j): int(np.isfinite(x[:, j]).sum()) for j in FILL}
    out["state_dimension_r17"] = D
    return out


def transform_data_r17(data, fitted):
    result = _transform10(data, fitted)
    for ws in result.values():
        for w in ws:
            x = np.asarray(w["state"], float).copy()
            for j in FILL:
                x[:, j] = np.where(np.isfinite(x[:, j]), x[:, j], fitted["state_fill_median"][str(j)])
            assert x.shape[1] == D and np.isfinite(x).all(), "R17: 22 finite state values required after filling"
            w["state"] = x
    return result


def standardize_r17(train, val, test, feature_cols=None):
    dim = np.asarray(next(iter(train.values()))[0]["state"]).shape[1]
    return _standardize(train, val, test, feature_cols=list(range(dim - N_CONT, dim)))


def install17():
    r13.SOURCES["INT"] = (DATA17, DATA17_SHA)   # r13.build reads SOURCES at call time
    rre.aligned_cohort_r10 = aligned_cohort_r17  # r13.build calls rre.aligned_cohort_r10
    rcr.fit_preprocessor = fit_preprocessor_r17  # run_seed_r12: rcr.fit_preprocessor / rcr.transform_data
    rcr.transform_data = transform_data_r17
    rcr.standardize_train_val_test_from_train = standardize_r17
