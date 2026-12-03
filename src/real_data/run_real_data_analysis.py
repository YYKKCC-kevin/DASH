import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import torch
from copy import deepcopy
import os
import random

DEFAULT_REAL_DATA_PATH = os.environ.get(
    "DASH_IDR_REAL_DATA",
    "data/real_data/real_data_all_test.pkl",
)

from analyze_real_data import (
    standardize_state_features,
    convert_data_format,
    predict_with_model,
    predict_with_svr,
    collect_all_actions,
    plot_action_distributions
)

from real_data_ope import (
    behavior_model_diagnostics,
    build_ope_step_dataframe,
    fit_behavior_dose_model,
    infer_state_feature_cols,
    run_ope_suite,
)

from modeling_methods import (
    set_global_seed,
    set_all_seeds,
    phi_schedule,
    WindowedDoseNet,
    train_dc_with_aux_fast,
    train_dc_with_aux_fast2,
    train_dc_with_aux_fast3,
    dc_algorithm_hete_nn_fast,
    train_dc_aux_only,
    train_dc_svr_only,
    train_aux_dc_svr_only
)

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def rescale_value_diff_dict(data_dict, mode="multiply", factor=10.0, exp_alpha=3.0, eps=1e-6):
    all_vd = [
        float(w["value_diff"])
        for windows in data_dict.values()
        for w in windows
        if "value_diff" in w and w["value_diff"] is not None
    ]
    all_r2 = [
        float(x)
        for windows in data_dict.values()
        for w in windows
        for x in w.get("reward2", [])
        if x is not None and not np.isnan(float(x))
    ]

    if len(all_vd) == 0:
        raise ValueError("No valid value_diff found.")
    if len(all_r2) == 0:
        raise ValueError("No valid reward2 found.")

    min_vd = float(np.min(all_vd))
    max_vd = float(np.max(all_vd))
    shift_vd = -min_vd + eps if min_vd <= 0 else eps
    shifted_max_vd = max_vd + shift_vd

    min_r2 = float(np.min(all_r2))
    max_r2 = float(np.max(all_r2))
    shift_r2 = -min_r2 + eps if min_r2 <= 0 else eps
    shifted_max_r2 = max_r2 + shift_r2

    new_dict = {}
    for pid, windows in data_dict.items():
        new_windows = []
        for w in windows:
            w_new = dict(w)
            vd_old = float(w_new["value_diff"])
            vd_shifted = vd_old + shift_vd

            if mode == "multiply":
                vd_new = vd_shifted * factor
            elif mode == "exp":
                if shifted_max_vd <= eps:
                    vd_new = 1.0
                else:
                    x = vd_shifted / shifted_max_vd
                    vd_new = np.expm1(exp_alpha * x)
            else:
                raise ValueError("mode must be 'multiply' or 'exp'")

            w_new["value_diff"] = float(vd_new)

            reward2_new = []
            for r in w_new.get("reward2", []):
                r_old = float(r)
                r_shifted = r_old + shift_r2
                if mode == "multiply":
                    r_new = r_shifted * factor
                elif mode == "exp":
                    if shifted_max_r2 <= eps:
                        r_new = 1.0
                    else:
                        x = r_shifted / shifted_max_r2
                        r_new = np.expm1(exp_alpha * x)
                reward2_new.append(float(r_new))
            w_new["reward2"] = reward2_new
            new_windows.append(w_new)
        new_dict[pid] = new_windows

    new_all_vd = [w["value_diff"] for windows in new_dict.values() for w in windows]
    new_all_r2 = [x for windows in new_dict.values() for w in windows for x in w.get("reward2", [])]
    info = {
        "mode": mode,
        "factor": factor,
        "exp_alpha": exp_alpha,
        "original_min": min_vd,
        "original_max": max_vd,
        "shift_added_value_diff": shift_vd,
        "new_min": float(np.min(new_all_vd)),
        "new_max": float(np.max(new_all_vd)),
        "new_mean": float(np.mean(new_all_vd)),
        "reward2_original_min": min_r2,
        "reward2_original_max": max_r2,
        "shift_added_reward2": shift_r2,
        "reward2_new_min": float(np.min(new_all_r2)),
        "reward2_new_max": float(np.max(new_all_r2)),
        "reward2_new_mean": float(np.mean(new_all_r2)),
    }
    return new_dict, info


def build_dict_new_from_raw_pickle(
    pkl_path=DEFAULT_REAL_DATA_PATH,
    *,
    dict_all=None,
    dose_shift=-1.0,
    reward_mode="avg_minmax",
    reward_keys=("reward_bmi", "reward_cho", "reward_choldl", "reward_chononhdl", "reward_chohdl"),
    negate_reward_keys=None,
    filter_empty_aux_reward=True,
    reward_scale_mode="multiply",
    reward_scale_factor=10.0,
    reward_scale_exp_alpha=3.0,
    reward_scale_eps=1e-6,
    verbose=False,
):
    if negate_reward_keys is None:
        negate_reward_keys = set()
    else:
        negate_reward_keys = set(negate_reward_keys)

    if dict_all is None:
        if verbose:
            print(f"Reading: {pkl_path}")
        with open(pkl_path, "rb") as f:
            dict_all = pickle.load(f)
    else:
        dict_all = deepcopy(dict_all)

    for pid, entries in dict_all.items():
        for e in entries:
            e["drug_dosage"] = [float(a) + float(dose_shift) for a in e.get("drug_dosage", [])]

    def _has_empty_aux_reward(patient_windows):
        for w in patient_windows:
            for k in reward_keys:
                if k not in w:
                    return True
                v = w.get(k, [])
                if isinstance(v, list) and len(v) == 0:
                    return True
        return False

    if filter_empty_aux_reward and len(reward_keys) > 0:
        dict_work = {
            pid: windows
            for pid, windows in dict_all.items()
            if not _has_empty_aux_reward(windows)
        }
    else:
        dict_work = dict_all

    if len(dict_work) == 0:
        raise ValueError("After filtering, dict is empty.")

    def _aligned_reward_list(window, key, T):
        vals = window.get(key, [])
        if np.isscalar(vals):
            vals = [vals]
        vals = list(vals)
        if len(vals) < T:
            vals = vals + [np.nan] * (T - len(vals))
        elif len(vals) > T:
            vals = vals[:T]
        return [float(v) if v is not None else np.nan for v in vals]

    dict_reward = {}
    if reward_mode in {"avg_minmax", "pca"} and len(reward_keys) > 0:
        rows = []
        index_map = []
        for pid, windows in dict_work.items():
            for w_idx, w in enumerate(windows):
                T = len(w.get("state", []))
                if T == 0:
                    continue
                reward_lists = {
                    k: _aligned_reward_list(w, k, T)
                    for k in reward_keys
                }
                for t in range(T):
                    feat = []
                    for k in reward_keys:
                        v = reward_lists[k][t]
                        if k in negate_reward_keys and np.isfinite(v):
                            v = -v
                        feat.append(v)
                    rows.append(feat)
                    index_map.append((pid, w_idx, t))

        if len(rows) == 0:
            raise ValueError("No valid rows for reward reconstruction.")

        X = np.array(rows, dtype=float)

        if reward_mode == "avg_minmax":
            col_min = np.nanmin(X, axis=0)
            col_max = np.nanmax(X, axis=0)
            col_range = col_max - col_min
            col_range = np.where(np.isnan(col_range) | (col_range == 0), 1.0, col_range)
            col_min = np.where(np.isnan(col_min), 0.0, col_min)
            X_minmax = (X - col_min) / col_range
            row_scores = np.nanmean(X_minmax, axis=1)
        else:
            from sklearn.decomposition import PCA
            col_min = np.nanmin(X, axis=0)
            col_max = np.nanmax(X, axis=0)
            col_range = col_max - col_min
            col_range = np.where(np.isnan(col_range) | (col_range == 0), 1.0, col_range)
            col_min = np.where(np.isnan(col_min), 0.0, col_min)
            X_minmax = (X - col_min) / col_range

            col_mean = np.nanmean(X_minmax, axis=0)
            col_std = np.nanstd(X_minmax, axis=0)
            col_std = np.where(np.isnan(col_std) | (col_std == 0), 1.0, col_std)
            col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
            X_pca = (X_minmax - col_mean) / col_std
            X_pca = np.where(np.isnan(X_pca), 0.0, X_pca)
            pca = PCA(n_components=1)
            row_scores = pca.fit_transform(X_pca).ravel()

        for pid in dict_work:
            dict_reward[pid] = []
            for w in dict_work[pid]:
                T = len(w.get("state", []))
                dict_reward[pid].append({
                    "value_diff": w.get("value_diff", np.nan),
                    "drug_dosage": w.get("drug_dosage", []),
                    "state": w.get("state", []),
                    "reward2": [],
                })

        for score, (pid, w_idx, t) in zip(row_scores, index_map):
            dict_reward[pid][w_idx]["reward2"].append(float(score))
    else:
        for pid, windows in dict_work.items():
            new_list = []
            for w in windows:
                rd = list(w.get("reward2", [])) if w.get("reward2", None) is not None else []
                new_list.append({
                    "value_diff": w.get("value_diff", np.nan),
                    "drug_dosage": w.get("drug_dosage", []),
                    "state": w.get("state", []),
                    "reward2": rd,
                })
            dict_reward[pid] = new_list

    dict_new, scale_info = rescale_value_diff_dict(
        dict_reward,
        mode=reward_scale_mode,
        factor=reward_scale_factor,
        exp_alpha=reward_scale_exp_alpha,
        eps=reward_scale_eps,
    )

    if verbose:
        print(f"Input patients: {len(dict_all)}")
        print(f"Output patients: {len(dict_new)}")
        print(f"scale info: {scale_info}")

    return dict_new, scale_info


def build_dict_new(
    pkl_path=DEFAULT_REAL_DATA_PATH,
    *,
    dict_all=None,
    mode="avg_minmax",
    reward_keys=("reward_bmi", "reward_cho", "reward_choldl", "reward_chononhdl", "reward_chohdl"),
    negate_reward_keys=(),
    filter_empty_aux_reward=True,
    factor=3.0,
    eps=1e-6,
    scale_mode="multiply",
    exp_alpha=3.0,
    dose_shift=-1.0,
    verbose=False,
):
    return build_dict_new_from_raw_pickle(
        pkl_path=pkl_path,
        dict_all=dict_all,
        dose_shift=dose_shift,
        reward_mode=mode,
        reward_keys=reward_keys,
        negate_reward_keys=set(negate_reward_keys),
        filter_empty_aux_reward=filter_empty_aux_reward,
        reward_scale_mode=scale_mode,
        reward_scale_factor=factor,
        reward_scale_exp_alpha=exp_alpha,
        reward_scale_eps=eps,
        verbose=verbose,
    )


def _original_patient_id_from_key(pid):
    s = str(pid)
    if "__boot" in s:
        return s.split("__boot", 1)[0]
    if "_src_" in s:
        return s.rsplit("_src_", 1)[1]
    return s


def patient_level_split(patient_ids, train_size=0.6, seed=42):
    rng = np.random.default_rng(seed)
    ids = list(patient_ids)
    rng.shuffle(ids)
    n_train = int(round(float(train_size) * len(ids)))
    n_train = min(max(n_train, 0), len(ids))
    return ids[:n_train], ids[n_train:]


def split_train_val_test_by_patient(
    data_dict,
    train_ratio=0.60,
    val_ratio=0.20,
    test_ratio=0.20,
    seed=42,
):
    total = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if not np.isclose(total, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.")

    original_patient_ids = sorted(list(data_dict.keys()), key=lambda x: str(x))
    train_ids, temp_ids = patient_level_split(
        original_patient_ids,
        train_size=train_ratio,
        seed=seed,
    )
    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    val_ids, test_ids = patient_level_split(
        temp_ids,
        train_size=val_fraction_of_temp,
        seed=seed + 10007,
    )

    train = {pid: data_dict[pid] for pid in train_ids}
    val = {pid: data_dict[pid] for pid in val_ids}
    test = {pid: data_dict[pid] for pid in test_ids}
    assert_no_patient_leakage(train, val, test)
    return train, val, test, {
        "train_ids": [str(pid) for pid in train_ids],
        "val_ids": [str(pid) for pid in val_ids],
        "test_ids": [str(pid) for pid in test_ids],
    }


def bootstrap_augment_patient_dict(train_dict, multiplier=1, seed=0):
    """
    Patient-level bootstrap for this repository's dict format:
        {patient_id: [full trajectory windows]}

    Only patient IDs are changed for bootstrap copies; windows, actions, rewards,
    and covariates are deep-copied intact.
    """
    originals = {pid: deepcopy(windows) for pid, windows in train_dict.items()}
    source_ids = list(originals.keys())
    metadata = {
        "seed": int(seed),
        "multiplier": float(multiplier),
        "n_original_train_patients": len(source_ids),
        "n_bootstrap_copies": 0,
        "n_augmented_train_trajectories": len(source_ids),
        "n_unique_original_patients": len(source_ids),
        "source_map": {str(pid): str(pid) for pid in source_ids},
    }

    if multiplier <= 0 or len(source_ids) == 0:
        return originals, metadata

    rng = np.random.default_rng(seed)
    n_boot = int(round(float(multiplier) * len(source_ids)))
    sampled_indices = rng.integers(low=0, high=len(source_ids), size=n_boot)

    augmented = dict(originals)
    for k, src_idx in enumerate(sampled_indices):
        src_pid = source_ids[int(src_idx)]
        boot_pid = f"{src_pid}__boot{seed}_{k}"
        augmented[boot_pid] = deepcopy(originals[src_pid])
        metadata["source_map"][str(boot_pid)] = str(src_pid)

    metadata["n_bootstrap_copies"] = n_boot
    metadata["n_augmented_train_trajectories"] = len(augmented)
    return augmented, metadata


def _original_patient_id_set(obj, original_patient_col="original_patient_id"):
    if hasattr(obj, "columns"):
        col = original_patient_col if original_patient_col in obj.columns else "patient_id"
        return set(str(x) for x in obj[col].unique())
    if isinstance(obj, dict):
        return set(_original_patient_id_from_key(pid) for pid in obj.keys())
    ids = []
    for item in obj:
        if isinstance(item, dict):
            ids.append(str(item.get(original_patient_col, item.get("patient_id"))))
        else:
            ids.append(str(item))
    return set(ids)


def assert_no_patient_leakage(train_df, val_df, test_df, original_patient_col="original_patient_id"):
    train_ids = _original_patient_id_set(train_df, original_patient_col)
    val_ids = _original_patient_id_set(val_df, original_patient_col)
    test_ids = _original_patient_id_set(test_df, original_patient_col)

    assert train_ids.isdisjoint(val_ids), "Patient leakage: train and validation overlap."
    assert train_ids.isdisjoint(test_ids), "Patient leakage: train and test overlap."
    assert val_ids.isdisjoint(test_ids), "Patient leakage: validation and test overlap."


def fit_state_scalers(data_dict, feature_cols=None):
    all_states = []
    for windows in data_dict.values():
        for window in windows:
            state = np.asarray(window["state"], dtype=float)
            if state.size > 0:
                all_states.append(state)
    if not all_states:
        raise ValueError("No states found for scaler fitting.")
    all_states = np.vstack(all_states)
    state_dim = all_states.shape[1]
    if feature_cols is None:
        feature_cols = list(range(state_dim - 4, state_dim))
    else:
        feature_cols = [int(c) for c in feature_cols]
    scalers = {}
    for col_idx in feature_cols:
        scaler = StandardScaler()
        scaler.fit(all_states[:, col_idx].reshape(-1, 1))
        scalers[col_idx] = scaler
    return scalers


def apply_state_scalers(data_dict, scalers):
    out = {}
    for pid, windows in data_dict.items():
        out[pid] = []
        for window in windows:
            w_new = deepcopy(window)
            state = np.asarray(window["state"], dtype=float).copy()
            for col_idx, scaler in scalers.items():
                state[:, int(col_idx)] = scaler.transform(
                    state[:, int(col_idx)].reshape(-1, 1)
                ).ravel()
            w_new["state"] = state
            out[pid].append(w_new)
    return out


def standardize_train_val_test_from_train(train, val, test, feature_cols=None):
    scalers = fit_state_scalers(train, feature_cols=feature_cols)
    return (
        apply_state_scalers(train, scalers),
        apply_state_scalers(val, scalers),
        apply_state_scalers(test, scalers),
        scalers,
    )


def _softplus_numpy(x):
    x = np.asarray(x, dtype=float)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _iter_window_aux_rows(data_dict):
    rows = []
    for pid, windows in data_dict.items():
        for j, window in enumerate(windows):
            r2 = np.asarray(window.get("reward2", []), dtype=float)
            r2 = r2[np.isfinite(r2)]
            if r2.size == 0:
                continue
            rows.append({
                "patient_id": pid,
                "window_id": int(j),
                "aux_mean": float(np.mean(r2)),
                "primary_reward": float(window.get("value_diff", np.nan)),
            })
    return rows


def fit_primary_calibrated_aux_reward_dict(train_dict, ridge_alpha=1.0):
    """
    Calibrate this repository's existing step-level reward2 composite toward
    delayed primary window reward, using original training patients only.

    The raw multi-channel auxiliary fields are collapsed before this runner, so
    the calibration is intentionally applied to the available reward2 composite.
    """
    rows = _iter_window_aux_rows(train_dict)
    if len(rows) < 2:
        return None

    X = np.asarray([[row["aux_mean"]] for row in rows], dtype=float)
    y = np.asarray([row["primary_reward"] for row in rows], dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if X.shape[0] < 2:
        return None

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    ridge = Ridge(alpha=float(ridge_alpha))
    ridge.fit(Xs, y)

    train_step_raw = []
    for windows in train_dict.values():
        for window in windows:
            r2 = np.asarray(window.get("reward2", []), dtype=float)
            if r2.size == 0:
                continue
            pred = ridge.predict(scaler.transform(r2.reshape(-1, 1)))
            train_step_raw.extend(pred.tolist())

    train_step_raw = np.asarray(train_step_raw, dtype=float)
    train_step_raw = train_step_raw[np.isfinite(train_step_raw)]
    if train_step_raw.size == 0:
        return None

    transform = {
        "mu": float(np.mean(train_step_raw)),
        "sd": float(np.std(train_step_raw) + 1e-8),
    }
    return {
        "scaler": scaler,
        "ridge": ridge,
        "transform": transform,
        "ridge_alpha": float(ridge_alpha),
        "coef": float(ridge.coef_[0]) if np.ndim(ridge.coef_) > 0 else float(ridge.coef_),
        "intercept": float(ridge.intercept_),
        "n_train_windows": int(X.shape[0]),
        "train_raw_mean": float(transform["mu"]),
        "train_raw_sd": float(transform["sd"]),
    }


def apply_primary_calibrated_aux_reward_dict(
    data_dict,
    calibrator,
    temperature=1.0,
    out_key="reward2",
):
    """
    Replace reward2 by a nonnegative primary-calibrated auxiliary weight.
    The calibrator must have been fit on original training patients only.
    """
    if calibrator is None:
        return deepcopy(data_dict)

    scaler = calibrator["scaler"]
    ridge = calibrator["ridge"]
    params = calibrator["transform"]
    tau = max(float(temperature), 1e-8)

    out = {}
    for pid, windows in data_dict.items():
        out[pid] = []
        for window in windows:
            w_new = deepcopy(window)
            r2 = np.asarray(window.get("reward2", []), dtype=float)
            if r2.size > 0:
                raw = ridge.predict(scaler.transform(r2.reshape(-1, 1)))
                z = (raw - params["mu"]) / (params["sd"] * tau + 1e-8)
                w_new[out_key] = _softplus_numpy(z).astype(float).tolist()
                w_new["reward2_primary_calibrated_raw"] = raw.astype(float).tolist()
            out[pid].append(w_new)
    return out


def prepare_aux_reward_for_method(
    train_dict,
    method,
    aux_reward_type="simple_average",
    ridge_alpha=1.0,
    temperature=1.0,
):
    """
    Return a training dictionary for a method plus reporting metadata.
    Validation/test dictionaries are not transformed for evaluation.
    """
    if method != "rewards_2waynew" or aux_reward_type == "simple_average":
        return deepcopy(train_dict), {
            "aux_reward_type": aux_reward_type,
            "aux_calibration_used": False,
            "aux_calibration_n_train_windows": "",
            "aux_calibration_coef": "",
            "aux_calibration_intercept": "",
        }
    if aux_reward_type != "primary_calibrated":
        raise ValueError(f"Unknown aux_reward_type: {aux_reward_type}")

    calibrator = fit_primary_calibrated_aux_reward_dict(
        train_dict,
        ridge_alpha=ridge_alpha,
    )
    if calibrator is None:
        return deepcopy(train_dict), {
            "aux_reward_type": aux_reward_type,
            "aux_calibration_used": False,
            "aux_calibration_n_train_windows": 0,
            "aux_calibration_coef": "",
            "aux_calibration_intercept": "",
        }

    transformed = apply_primary_calibrated_aux_reward_dict(
        train_dict,
        calibrator,
        temperature=temperature,
    )
    meta = {
        "aux_reward_type": aux_reward_type,
        "aux_calibration_used": True,
        "aux_calibration_n_train_windows": int(calibrator["n_train_windows"]),
        "aux_calibration_coef": float(calibrator["coef"]),
        "aux_calibration_intercept": float(calibrator["intercept"]),
    }
    return transformed, meta


# ============================================================
# Window-level matching evaluation
# ============================================================


def _compute_weighted_metric(results, dict_all, threshold=0.0):
    metrics = {}
    for method, method_dict in results.items():
        total_vd = 0.0
        n_windows = 0
        ratios, vds = [], []
        for pid, pred_windows in method_dict.items():
            if pid not in dict_all:
                continue
            windows = dict_all[pid]
            for j, window in enumerate(windows):
                if j >= len(pred_windows):
                    continue
                obs = np.asarray(window['drug_dosage'], dtype=int)
                pred = np.round(np.asarray(pred_windows[j], dtype=float)).astype(int)
                L = min(len(obs), len(pred))
                if L == 0:
                    continue
                ratio = float(np.sum(pred[:L] == obs[:L]) / L)
                if ratio < threshold:
                    continue
                vd = float(window['value_diff'])
                total_vd += vd
                n_windows += 1
                ratios.append(ratio)
                vds.append(vd)
        weighted_vd = total_vd / n_windows if n_windows > 0 else 0.0
        metrics[method] = {
            'weighted_vd': weighted_vd,
            'n_windows': n_windows,
            'ratios': ratios,
            'vds': vds,
        }
    return metrics


def summarize_single_test_weighted_reward(results, dict_all, threshold=0.8):
    metrics = _compute_weighted_metric(results, dict_all, threshold=threshold)
    summary = {}
    for method, info in metrics.items():
        summary[method] = {
            'weighted_reward': float(info['weighted_vd']),
            'n_windows': int(info['n_windows']),
            'mean_ratio': float(np.mean(info['ratios'])) if info['n_windows'] > 0 else 0.0,
            'ratios': info['ratios'],
            'value_diffs': info['vds'],
        }
    return summary


def _summary_row_from_weighted_info(info):
    vds = np.asarray(info.get("value_diffs", []), dtype=float)
    ratios = np.asarray(info.get("ratios", []), dtype=float)
    return {
        "mean_reward": float(info.get("weighted_reward", 0.0)),
        "std_reward": float(np.std(vds)) if vds.size > 0 else 0.0,
        "median_reward": float(np.median(vds)) if vds.size > 0 else 0.0,
        "mean_n_matched": int(info.get("n_windows", 0)),
        "mean_match_ratio": float(np.mean(ratios)) if ratios.size > 0 else 0.0,
    }
