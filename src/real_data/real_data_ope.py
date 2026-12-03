import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _original_patient_id_from_key(pid):
    s = str(pid)
    if "__boot" in s:
        return s.split("__boot", 1)[0]
    if "_src_" in s:
        return s.rsplit("_src_", 1)[1]
    return s


def infer_state_feature_cols(df, prefix="state_"):
    return [c for c in df.columns if str(c).startswith(prefix)]


def build_ope_step_dataframe(
    data_dict,
    predictions_by_method=None,
    policy_prediction_cols=None,
    patient_col="patient_id",
    original_patient_col="original_patient_id",
    window_col="window_id",
    step_col="step_id",
    action_col="action_code",
    reward_col="primary_reward",
    state_prefix="state_",
    drop_bootstrap=True,
):
    """
    Flatten this repository's patient-window dict into a step-level dataframe.

    predictions_by_method may be:
        {method_name: {pid: [pred_window0, pred_window1, ...]}}
    """
    predictions_by_method = predictions_by_method or {}
    policy_prediction_cols = policy_prediction_cols or {
        method: f"pred_{method}" for method in predictions_by_method
    }

    rows = []
    for pid, windows in data_dict.items():
        original_pid = _original_patient_id_from_key(pid)
        is_bootstrap = str(pid) != str(original_pid)
        if drop_bootstrap and is_bootstrap:
            continue

        for j, window in enumerate(windows):
            state = np.asarray(window["state"], dtype=float)
            action = np.asarray(window["drug_dosage"], dtype=float).ravel()
            reward = float(window["value_diff"])
            if state.ndim != 2:
                continue
            T = min(state.shape[0], action.size)
            for t in range(T):
                row = {
                    patient_col: str(pid),
                    original_patient_col: str(original_pid),
                    "is_bootstrap_copy": bool(is_bootstrap),
                    window_col: int(j),
                    step_col: int(t),
                    action_col: int(np.clip(np.rint(action[t]), 0, 5)),
                    reward_col: reward,
                }
                for k in range(state.shape[1]):
                    row[f"{state_prefix}{k}"] = float(state[t, k])

                for method, pred_by_pid in predictions_by_method.items():
                    pred_col = policy_prediction_cols.get(method, f"pred_{method}")
                    pred_windows = pred_by_pid.get(pid)
                    if pred_windows is None or j >= len(pred_windows):
                        row[pred_col] = np.nan
                        continue
                    pred = np.asarray(pred_windows[j], dtype=float).ravel()
                    row[pred_col] = float(pred[t]) if t < pred.size else np.nan

                rows.append(row)

    return pd.DataFrame(rows)


def fit_behavior_dose_model(train_df, feature_cols, action_col="action_code"):
    """
    Fit p(A=a | H) using original training patients only.
    """
    X = train_df[feature_cols].to_numpy()
    y = train_df[action_col].astype(int).to_numpy()

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="lbfgs",
            penalty="l2",
            C=1.0,
            max_iter=2000,
            class_weight=None,
        ))
    ])

    model.fit(X, y)
    return model


def predict_observed_action_propensity(
    model,
    df,
    feature_cols,
    action_col="action_code",
    p_min=1e-3,
):
    """
    Return clipped p_hat(A_obs | H).
    """
    X = df[feature_cols].to_numpy()
    observed_a = df[action_col].astype(int).to_numpy()

    proba = model.predict_proba(X)
    classes = model.named_steps["clf"].classes_
    class_to_index = {int(c): k for k, c in enumerate(classes)}

    p_obs = np.zeros(len(df), dtype=float)
    for i, a in enumerate(observed_a):
        if int(a) in class_to_index:
            p_obs[i] = proba[i, class_to_index[int(a)]]

    p_obs = np.clip(p_obs, p_min, 1.0)
    return p_obs


def behavior_model_diagnostics(
    model,
    df,
    feature_cols,
    action_col="action_code",
    p_min=1e-3,
    cv_log_loss=False,
):
    p_obs = predict_observed_action_propensity(
        model,
        df,
        feature_cols=feature_cols,
        action_col=action_col,
        p_min=p_min,
    )
    counts = df[action_col].astype(int).value_counts(normalize=True).sort_index()
    out = {
        "n_rows": int(len(df)),
        "dose_freq": {str(int(k)): float(v) for k, v in counts.items()},
        "propensity_min": float(np.min(p_obs)) if len(p_obs) else np.nan,
        "propensity_max": float(np.max(p_obs)) if len(p_obs) else np.nan,
        "propensity_q01": float(np.quantile(p_obs, 0.01)) if len(p_obs) else np.nan,
        "propensity_q05": float(np.quantile(p_obs, 0.05)) if len(p_obs) else np.nan,
        "propensity_q50": float(np.quantile(p_obs, 0.50)) if len(p_obs) else np.nan,
        "propensity_q95": float(np.quantile(p_obs, 0.95)) if len(p_obs) else np.nan,
        "n_clipped_propensity": int(np.sum(p_obs <= p_min + 1e-15)),
        "cv_log_loss": np.nan,
    }

    if cv_log_loss:
        y = df[action_col].astype(int).to_numpy()
        _, class_counts = np.unique(y, return_counts=True)
        n_splits = int(min(5, np.min(class_counts))) if len(class_counts) else 0
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
            proba = cross_val_predict(
                model,
                df[feature_cols].to_numpy(),
                y,
                cv=cv,
                method="predict_proba",
            )
            classes = np.sort(np.unique(y))
            out["cv_log_loss"] = float(log_loss(y, proba, labels=classes))

    return out


def estimate_discrete_snipw_value(
    df,
    pred_col,
    reward_col="primary_reward",
    action_col="action_code",
    propensity_col="p_obs",
    patient_col="patient_id",
    window_col="window_id",
    truncation=None,
):
    """
    Discrete-grid self-normalized IPW OPE.
    """
    work = df.copy()

    pred_cont = work[pred_col].to_numpy()
    pred_grid = np.clip(np.rint(pred_cont), 0, 5).astype(int)
    obs_a = work[action_col].astype(int).to_numpy()
    p_obs = work[propensity_col].to_numpy()

    work["_step_weight"] = (obs_a == pred_grid).astype(float) / p_obs

    group_cols = [patient_col, window_col]
    win = work.groupby(group_cols).agg(
        window_weight=("_step_weight", "mean"),
        reward=(reward_col, "first"),
        n_steps=("_step_weight", "size"),
        match_ratio=("_step_weight", lambda x: np.mean(np.asarray(x) > 0)),
    ).reset_index()

    if truncation is not None:
        win["window_weight"] = np.minimum(win["window_weight"], float(truncation))

    return _snipw_summary_from_window_weights(win, reward_col="reward")


def triangular_kernel_unnormalized(x, bandwidth):
    """
    Unnormalized triangular kernel on coded dose scale.
    K_b(x) = max(1 - |x| / b, 0)
    """
    return np.maximum(1.0 - np.abs(x) / float(bandwidth), 0.0)


def estimate_kernelized_snipw_value(
    df,
    pred_col,
    bandwidth,
    reward_col="primary_reward",
    action_col="action_code",
    propensity_col="p_obs",
    patient_col="patient_id",
    window_col="window_id",
    truncation=None,
):
    """
    Kernelized self-normalized IPW OPE.
    """
    work = df.copy()

    pred_cont = np.clip(work[pred_col].to_numpy(), 0.0, 5.0)
    obs_a = work[action_col].astype(float).to_numpy()
    p_obs = work[propensity_col].to_numpy()

    k = triangular_kernel_unnormalized(obs_a - pred_cont, bandwidth)
    work["_step_weight"] = k / p_obs
    work["_kernel_score"] = k

    group_cols = [patient_col, window_col]
    win = work.groupby(group_cols).agg(
        window_weight=("_step_weight", "mean"),
        reward=(reward_col, "first"),
        n_steps=("_step_weight", "size"),
        mean_kernel_score=("_kernel_score", "mean"),
        positive_kernel_ratio=("_kernel_score", lambda x: np.mean(np.asarray(x) > 0)),
    ).reset_index()

    if truncation is not None:
        win["window_weight"] = np.minimum(win["window_weight"], float(truncation))

    out = _snipw_summary_from_window_weights(win, reward_col="reward")
    out.update({
        "mean_kernel_score": float(win["mean_kernel_score"].mean()) if len(win) else np.nan,
        "mean_positive_kernel_ratio": float(win["positive_kernel_ratio"].mean()) if len(win) else np.nan,
    })
    return out


def _snipw_summary_from_window_weights(win, reward_col="reward"):
    weights = win["window_weight"].to_numpy()
    rewards = win[reward_col].to_numpy()

    positive = weights > 0
    base = {
        "n_windows": int(len(win)),
        "n_positive_weight_windows": int(positive.sum()),
        "mean_weight": float(np.mean(weights)) if len(weights) else np.nan,
        "max_weight": float(np.max(weights)) if len(weights) else np.nan,
        "weight_q50": float(np.quantile(weights, 0.50)) if len(weights) else np.nan,
        "weight_q90": float(np.quantile(weights, 0.90)) if len(weights) else np.nan,
        "weight_q95": float(np.quantile(weights, 0.95)) if len(weights) else np.nan,
        "weight_q99": float(np.quantile(weights, 0.99)) if len(weights) else np.nan,
    }
    if weights.sum() <= 0:
        base.update({"value": np.nan, "ess": 0.0})
        return base

    value = float(np.sum(weights * rewards) / np.sum(weights))
    ess = float((np.sum(weights) ** 2) / np.sum(weights ** 2)) if np.sum(weights ** 2) > 0 else 0.0
    base.update({"value": value, "ess": ess})
    return base


def patient_level_bootstrap_ope(
    test_df,
    estimate_fn,
    patient_col="original_patient_id",
    n_boot=500,
    seed=0,
    **estimate_kwargs,
):
    """
    Patient-level bootstrap for OPE uncertainty.
    """
    rng = np.random.default_rng(seed)
    patient_ids = np.array(sorted(test_df[patient_col].unique()))

    values = []
    for b in range(n_boot):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)

        parts = []
        for k, pid in enumerate(sampled):
            part = test_df[test_df[patient_col] == pid].copy()
            part["_bootstrap_eval_patient_id"] = f"{pid}__evalboot{b}_{k}"
            parts.append(part)

        boot_df = pd.concat(parts, axis=0, ignore_index=True)
        out = estimate_fn(boot_df, **estimate_kwargs)
        values.append(out["value"])

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "boot_mean": np.nan,
            "boot_se": np.nan,
            "boot_ci_low": np.nan,
            "boot_ci_high": np.nan,
            "n_boot_valid": 0,
        }

    return {
        "boot_mean": float(np.mean(values)),
        "boot_se": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
        "boot_ci_low": float(np.quantile(values, 0.025)),
        "boot_ci_high": float(np.quantile(values, 0.975)),
        "n_boot_valid": int(len(values)),
    }


def run_ope_suite(
    test_df,
    behavior_model,
    feature_cols,
    policy_prediction_cols,
    action_col="action_code",
    reward_col="primary_reward",
    patient_col="original_patient_id",
    window_col="window_id",
    p_min=1e-3,
    kernel_bandwidths=(0.5, 1.0, 1.5, 2.0),
    truncation_grid=(None, 5, 10, 20, 50),
    bootstrap_se=False,
    n_boot=500,
    seed=0,
):
    work = test_df.copy()
    work["p_obs"] = predict_observed_action_propensity(
        behavior_model,
        work,
        feature_cols=feature_cols,
        action_col=action_col,
        p_min=p_min,
    )

    rows = []

    for method_name, pred_col in policy_prediction_cols.items():
        method_df = work.dropna(subset=[pred_col]).copy()

        for trunc in truncation_grid:
            out = estimate_discrete_snipw_value(
                method_df,
                pred_col=pred_col,
                reward_col=reward_col,
                action_col=action_col,
                propensity_col="p_obs",
                patient_col=patient_col,
                window_col=window_col,
                truncation=trunc,
            )

            row = {
                "method": method_name,
                "ope_type": "discrete_snipw",
                "bandwidth": None,
                "truncation": "none" if trunc is None else trunc,
                **out,
            }

            if bootstrap_se:
                boot = patient_level_bootstrap_ope(
                    method_df,
                    estimate_fn=estimate_discrete_snipw_value,
                    patient_col=patient_col,
                    n_boot=n_boot,
                    seed=seed,
                    pred_col=pred_col,
                    reward_col=reward_col,
                    action_col=action_col,
                    propensity_col="p_obs",
                    window_col=window_col,
                    truncation=trunc,
                )
                row.update(boot)

            rows.append(_add_ope_stability_flags(row))

        for bw in kernel_bandwidths:
            for trunc in truncation_grid:
                out = estimate_kernelized_snipw_value(
                    method_df,
                    pred_col=pred_col,
                    bandwidth=bw,
                    reward_col=reward_col,
                    action_col=action_col,
                    propensity_col="p_obs",
                    patient_col=patient_col,
                    window_col=window_col,
                    truncation=trunc,
                )

                row = {
                    "method": method_name,
                    "ope_type": "kernelized_snipw",
                    "bandwidth": bw,
                    "truncation": "none" if trunc is None else trunc,
                    **out,
                }

                if bootstrap_se:
                    boot = patient_level_bootstrap_ope(
                        method_df,
                        estimate_fn=estimate_kernelized_snipw_value,
                        patient_col=patient_col,
                        n_boot=n_boot,
                        seed=seed,
                        pred_col=pred_col,
                        bandwidth=bw,
                        reward_col=reward_col,
                        action_col=action_col,
                        propensity_col="p_obs",
                        window_col=window_col,
                        truncation=trunc,
                    )
                    row.update(boot)

                rows.append(_add_ope_stability_flags(row))

    return pd.DataFrame(rows)


def _add_ope_stability_flags(row, min_ess=10.0, min_positive_windows=5):
    flags = []
    ess = row.get("ess", np.nan)
    n_pos = row.get("n_positive_weight_windows", 0)
    if np.isfinite(ess) and ess < min_ess:
        flags.append("low_ess")
    if int(n_pos) < int(min_positive_windows):
        flags.append("few_positive_weight_windows")
    row["unstable"] = bool(flags)
    row["stability_flags"] = ";".join(flags)
    return row
