"""Reward preprocessing fitted on the training patients only.

Held-out auxiliary values may lie outside the training range; they are neither clipped nor used to refit parameters."""
from copy import deepcopy
import numpy as np

AUX_KEYS = ("reward_bmi", "reward_cho", "reward_choldl", "reward_chononhdl", "reward_chohdl")


def retained_cohort(raw):
    return {p: ws for p, ws in raw.items()
            if all(k in w and not (isinstance(w[k], list) and len(w[k]) == 0)
                   for w in ws for k in AUX_KEYS)}


def aligned_cohort(raw):
    """Exclude whole patients when state/action/channel correspondence is unclear.

    No independent row dropping, prefix truncation, or guessed realignment is
    permitted in this analysis. Original records remain untouched.
    """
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
            if any(len(w.get(k, [])) != n for k in AUX_KEYS):
                failures.add("state_auxiliary_length")
            values = [w.get("value_diff", np.nan), *actions]
            values += [v for row in states for v in np.asarray(row).ravel()]
            values += [v for k in AUX_KEYS for v in w.get(k, [])]
            if not all(np.isfinite(np.asarray(v, dtype=float)).all() for v in values):
                failures.add("nonfinite")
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


def auxiliary_matrix(window):
    n = len(window.get("state", []))
    columns = []
    for key in AUX_KEYS:
        values = window.get(key, [])
        if np.isscalar(values):
            values = [values]
        values = list(values)[:n] + [np.nan] * max(0, n - len(values))
        columns.append([float(np.asarray(v).ravel()[0]) if v is not None and np.asarray(v).size else np.nan for v in values])
    return np.asarray(columns, dtype=float).T


def fit_preprocessor(training):
    x = np.vstack([auxiliary_matrix(w) for ws in training.values() for w in ws])
    lo, hi = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
    if not np.isfinite(lo).all():
        raise ValueError("An auxiliary channel has no finite training observations")
    span = np.where(hi > lo, hi - lo, 1.0)
    score = np.nanmean((x - lo) / span, axis=1)
    if not np.isfinite(score).all():
        raise ValueError("A training step has no finite auxiliary channel")
    primary = np.asarray([float(w["value_diff"]) for ws in training.values() for w in ws])
    if not np.isfinite(primary).all():
        raise ValueError("Missing primary reward in training data")
    return {"aux_min": lo.tolist(), "aux_max": hi.tolist(), "aux_range": span.tolist(),
            "primary_shift": float(max(0., -primary.min()) + 1e-6),
            "aux_shift": float(max(0., -score.min()) + 1e-6), "factor": 10.0,
            "n_fit_patients": len(training), "n_fit_windows": len(primary)}


def transform_data(data, fitted):
    lo, span = np.asarray(fitted["aux_min"]), np.asarray(fitted["aux_range"])
    result = {}
    for pid, windows in data.items():
        result[pid] = []
        for w in windows:
            score = np.nanmean((auxiliary_matrix(w) - lo) / span, axis=1)
            result[pid].append({"state": deepcopy(w["state"]),
                "drug_dosage": [float(a) - 1. for a in w["drug_dosage"]],
                "value_diff": (float(w["value_diff"]) + fitted["primary_shift"]) * fitted["factor"],
                "reward2": (score + fitted["aux_shift"]) * fitted["factor"]})
    return result


def encode_categories(training, heldout):
    """One-hot first three state coordinates, retaining four numeric columns.

    Categories are learned solely from training patients. An unseen category
    gets an all-zero block (the sklearn handle_unknown='ignore' convention).
    """
    states = np.vstack([w["state"] for ws in training.values() for w in ws])
    categories = [np.unique(states[:, j]) for j in range(3)]
    def apply(data):
        out = deepcopy(data)
        for ws in out.values():
            for w in ws:
                x = np.asarray(w["state"], dtype=float)
                w["state"] = np.column_stack(
                    [*(x[:, j, None] == levels for j, levels in enumerate(categories)), x[:, 3:]])
        return out
    return apply(training), apply(heldout), {"category_counts": [len(c) for c in categories],
        "feature_dimension": int(sum(map(len, categories)) + states.shape[1] - 3),
        "unknown_categories": "all-zero block"}


def bootstrap_ratio_scores(numerator, denominator, draws):
    """Resample patient contributions, preserving multiplicity and method pairing."""
    num = np.asarray(numerator, dtype=float)[draws].sum(axis=1)
    den = np.asarray(denominator, dtype=float)[draws].sum(axis=1)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
