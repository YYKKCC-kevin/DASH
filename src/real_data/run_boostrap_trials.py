import json
import os
from copy import deepcopy

import matplotlib

matplotlib.use("Agg")
import numpy as np

from analyze_real_data import predict_with_svr
from real_data_ope import (
    behavior_model_diagnostics,
    build_ope_step_dataframe,
    fit_behavior_dose_model,
    infer_state_feature_cols,
    run_ope_suite,
)
from run_real_data_analysis import (
    _summary_row_from_weighted_info,
    assert_no_patient_leakage,
    bootstrap_augment_patient_dict,
    build_dict_new,
    convert_data_format,
    predict_with_model,
    prepare_aux_reward_for_method,
    split_train_val_test_by_patient,
    standardize_train_val_test_from_train,
    summarize_single_test_weighted_reward,
)
from modeling_methods import (
    dc_algorithm_hete_nn_fast,
    pick_device,
    set_all_seeds,
    train_dc_aux_only,
    train_dc_svr_only,
    train_dc_with_aux_fast3,
)
from modeling_methods_simu import (
    compute_grid_policy_match_diagnostics,
    predict_broadcast_q_regression,
    predict_grid_policy,
    prediction_dose_distribution,
    train_broadcast_q_regression,
    train_grid_sal,
    train_grid_sowl_full_trajectory,
)


REAL_DATA_PATH = os.environ.get(
    "DASH_IDR_REAL_DATA",
    "data/real_data/real_data_all_test.pkl",
)
OUT_DIR = os.environ.get(
    "DASH_IDR_BOOTSTRAP_OUT",
    "results/real_data/recomputed/bootstrap_trials",
)
SEEDS = list(range(40, 50))
MAIN_THRESHOLD = 0.8
MATCH_THRESHOLDS = [0.6, 0.7, 0.8, 0.9]
OPE_P_MIN = 1e-3
BOOTSTRAP_SEED_BASE = 20260426


METHOD_ORDER = [
    "rewards_2waynew",
    "rewards_est",
    "aux_only",
    "rewards_svr",
    "grid_sowl",
    "grid_sal",
    "broadcast_qreg",
]


METHOD_LABELS = {
    "rewards_2waynew": "Reward shaping",
    "rewards_est": "Window NN",
    "aux_only": "Aux NN",
    "rewards_svr": "Window-SVR",
    "grid_sowl": "Grid-SOWL",
    "grid_sal": "Grid-SAL",
    "broadcast_qreg": "Broadcast Q-reg",
}


REWARD_SHAPING_CFG = {
    "bootstrap_multiplier": 2,
    "phi_n": 1.2,
    "eta": 5.0,
    "rho_tail": 0.05,
    "hidden": (16, 16),
    "dmax": 5.0,
    "link": "sigmoid",
    "gamma_main": 0.9,
    "alpha_aux_shape": 0.6,
    "alpha_sh": 0.6,
    "tau_sh": 0.75,
    "lambda_win": 0.2,
    "lambda_sh": 1.0,
    "lambda_dc_aux": 1.0,
    "propensity_weighting": "stabilized_clip10",
    "propensity_p_min": 1e-3,
    "propensity_clip": 10.0,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 100,
    "reward_epochs": 140,
    "qw_epochs": 140,
    "reward_hidden": (16, 16),
    "qw_hidden": (16, 16),
    "warm_start_epochs": 20,
    "warm_start_loss": "l1",
    "reward_cap_quantile": 0.99,
    "use_standardized_shaping": True,
    "max_grad_norm": 5.0,
    "patience_dc": 12,
    "patience_q": 8,
    "maxq_grid": 41,
    "maxq_chunk": 4096,
    "verbose": False,
}


WINDOW_NN_CFG = {
    "bootstrap_multiplier": 0,
    "phi_n": 1.2,
    "eta": 5.0,
    "rho_tail": 0.05,
    "lambda_n": 1e-4,
    "tol": 1e-8,
    "max_iter": 180,
    "lr": 5e-3,
    "link": "sigmoid",
    "hidden": (16, 16),
    "dmax": 5.0,
    "weight_decay": 1e-4,
    "print_every": 9999,
    "use_compile": False,
    "warm_start_epochs": 20,
    "warm_start_loss": "l1",
    "verbose": False,
}


AUX_NN_CFG = {
    "bootstrap_multiplier": 2,
    "phi_n": 1.2,
    "eta": 5.0,
    "rho_tail": 0.05,
    "hidden": (16, 16),
    "dmax": 5.0,
    "link": "sigmoid",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 200,
    "print_every": 9999,
    "warm_start_epochs": 20,
    "warm_start_loss": "l1",
    "verbose": False,
}


WINDOW_SVR_CFG = {
    "bootstrap_multiplier": 0,
    "phi": 1.2,
    "C": 5.0,
    "epsilon": 0.03,
    "gamma": 0.5,
    "max_dc_iter": 8,
    "tol": 1e-3,
    "clip_range": (0.0, 5.0),
    "verbose": False,
}


GRID_SOWL_CFG = {
    "bootstrap_multiplier": 0,
    "grid_step": 1.0,
    "hidden": (16, 16),
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 200,
    "batch_size": None,
    "patience": 20,
    "max_grad_norm": 5.0,
    "tau_R": 1.0,
    "verbose": False,
}


GRID_SAL_CFG = {
    "bootstrap_multiplier": 0,
    "grid_step": 1.0,
    "hidden": (16, 16),
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 200,
    "batch_size": None,
    "patience": 20,
    "max_grad_norm": 5.0,
    "tau_R": 1.0,
    "alpha_mode": "uniform",
    "verbose": False,
}


BROADCAST_QREG_CFG = {
    "bootstrap_multiplier": 0,
    "q_grid_step": 0.25,
    "gamma_q": 0.9,
    "lambda_support": 0.0,
    "regressor_type": "rf",
    "verbose": False,
}


def jsonable(obj):
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    return obj


def bootstrap_train(train_std, multiplier, seed):
    if multiplier <= 0:
        meta = {
            "n_original_train_patients": len(train_std),
            "n_bootstrap_copies": 0,
            "n_augmented_train_trajectories": len(train_std),
            "n_unique_original_patients": len(train_std),
        }
        return deepcopy(train_std), meta
    return bootstrap_augment_patient_dict(
        train_std,
        multiplier=multiplier,
        seed=BOOTSTRAP_SEED_BASE + int(seed) + int(multiplier),
    )


def train_predict_method(method, train_std, val_std, test_std, window_num, seed, device):
    set_all_seeds(int(seed) * 1000 + METHOD_ORDER.index(method))

    if method == "rewards_2waynew":
        prepared, aux_meta = prepare_aux_reward_for_method(
            train_std,
            method,
            aux_reward_type="primary_calibrated",
            ridge_alpha=1.0,
            temperature=1.0,
        )
        fit_train, boot_meta = bootstrap_train(
            prepared,
            REWARD_SHAPING_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {k: v for k, v in REWARD_SHAPING_CFG.items() if k != "bootstrap_multiplier"}
        policy, _qw = train_dc_with_aux_fast3(
            fit_train,
            window_num=window_num,
            device=device,
            upper=5.0,
            **cfg,
        )
        return (
            predict_with_model(val_std, policy, window_num, device),
            predict_with_model(test_std, policy, window_num, device),
            {**boot_meta, **aux_meta},
        )

    if method == "rewards_est":
        fit_train, boot_meta = bootstrap_train(
            train_std,
            WINDOW_NN_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {k: v for k, v in WINDOW_NN_CFG.items() if k != "bootstrap_multiplier"}
        model, _losses = dc_algorithm_hete_nn_fast(
            fit_train,
            window_num=window_num,
            device=device,
            **cfg,
        )
        return (
            predict_with_model(val_std, model, window_num, device),
            predict_with_model(test_std, model, window_num, device),
            boot_meta,
        )

    if method == "aux_only":
        fit_train, boot_meta = bootstrap_train(
            train_std,
            AUX_NN_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {k: v for k, v in AUX_NN_CFG.items() if k != "bootstrap_multiplier"}
        policy = train_dc_aux_only(
            fit_train,
            window_num=window_num,
            device=device,
            **cfg,
        )
        return (
            predict_with_model(val_std, policy, window_num, device),
            predict_with_model(test_std, policy, window_num, device),
            boot_meta,
        )

    if method == "rewards_svr":
        fit_train, boot_meta = bootstrap_train(
            train_std,
            WINDOW_SVR_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {k: v for k, v in WINDOW_SVR_CFG.items() if k != "bootstrap_multiplier"}
        model = train_dc_svr_only(fit_train, window_num=window_num, **cfg)
        return (
            predict_with_svr(val_std, model, window_num),
            predict_with_svr(test_std, model, window_num),
            boot_meta,
        )

    if method == "grid_sowl":
        fit_train, boot_meta = bootstrap_train(
            train_std,
            GRID_SOWL_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {k: v for k, v in GRID_SOWL_CFG.items() if k != "bootstrap_multiplier"}
        model, action_grid, info = train_grid_sowl_full_trajectory(
            fit_train,
            window_num=window_num,
            device=device,
            normalize_by_T=True,
            **cfg,
        )
        val_pred = predict_grid_policy(val_std, model, action_grid, window_num, device=device)
        test_pred = predict_grid_policy(test_std, model, action_grid, window_num, device=device)
        val_diag = compute_grid_policy_match_diagnostics(val_std, val_pred, action_grid, window_num)
        test_diag = compute_grid_policy_match_diagnostics(test_std, test_pred, action_grid, window_num)
        meta = {
            **boot_meta,
            "grid_step": float(info.get("grid_step", cfg["grid_step"])),
            "train_weighted_ce": float(info.get("train_weighted_ce", np.nan)),
            "val_stagewise_match_rate": float(val_diag.get("stagewise_match_rate", np.nan)),
            "val_full_trajectory_match_rate": float(val_diag.get("trajectory_full_match_rate", np.nan)),
            "test_stagewise_match_rate": float(test_diag.get("stagewise_match_rate", np.nan)),
            "test_full_trajectory_match_rate": float(test_diag.get("trajectory_full_match_rate", np.nan)),
            "test_pred_dose_distribution": json.dumps(
                prediction_dose_distribution(test_pred), sort_keys=True
            ),
        }
        return val_pred, test_pred, meta

    if method == "grid_sal":
        fit_train, boot_meta = bootstrap_train(
            train_std,
            GRID_SAL_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {
            k: v
            for k, v in GRID_SAL_CFG.items()
            if k not in {"bootstrap_multiplier", "alpha_mode"}
        }
        model, action_grid, info = train_grid_sal(
            fit_train,
            window_num=window_num,
            device=device,
            **cfg,
        )
        val_pred = predict_grid_policy(val_std, model, action_grid, window_num, device=device)
        test_pred = predict_grid_policy(test_std, model, action_grid, window_num, device=device)
        val_diag = compute_grid_policy_match_diagnostics(val_std, val_pred, action_grid, window_num)
        test_diag = compute_grid_policy_match_diagnostics(test_std, test_pred, action_grid, window_num)
        meta = {
            **boot_meta,
            "alpha_mode": "uniform",
            "grid_step": float(info.get("grid_step", cfg["grid_step"])),
            "train_weighted_ce": float(info.get("train_weighted_ce", np.nan)),
            "val_stagewise_match_rate": float(val_diag.get("stagewise_match_rate", np.nan)),
            "val_full_trajectory_match_rate": float(val_diag.get("trajectory_full_match_rate", np.nan)),
            "test_stagewise_match_rate": float(test_diag.get("stagewise_match_rate", np.nan)),
            "test_full_trajectory_match_rate": float(test_diag.get("trajectory_full_match_rate", np.nan)),
            "test_pred_dose_distribution": json.dumps(
                prediction_dose_distribution(test_pred), sort_keys=True
            ),
        }
        return val_pred, test_pred, meta

    if method == "broadcast_qreg":
        fit_train, boot_meta = bootstrap_train(
            train_std,
            BROADCAST_QREG_CFG["bootstrap_multiplier"],
            seed,
        )
        cfg = {k: v for k, v in BROADCAST_QREG_CFG.items() if k != "bootstrap_multiplier"}
        q_model, q_behavior_model, q_grid, info = train_broadcast_q_regression(
            fit_train,
            window_num=window_num,
            seed=seed,
            **cfg,
        )
        val_pred, val_info = predict_broadcast_q_regression(
            val_std,
            q_model,
            q_behavior_model,
            window_num,
            q_grid_step=cfg["q_grid_step"],
            lambda_support=cfg["lambda_support"],
            q_grid=q_grid,
        )
        test_pred, test_info = predict_broadcast_q_regression(
            test_std,
            q_model,
            q_behavior_model,
            window_num,
            q_grid_step=cfg["q_grid_step"],
            lambda_support=cfg["lambda_support"],
            q_grid=q_grid,
        )
        meta = {
            **boot_meta,
            "q_grid_step": float(info.get("q_grid_step", cfg["q_grid_step"])),
            "gamma_q": float(info.get("gamma_q", cfg["gamma_q"])),
            "lambda_support": float(info.get("lambda_support", cfg["lambda_support"])),
            "q_train_mse": float(info.get("q_train_mse", np.nan)),
            "reward_assignment": info.get("reward_assignment", "broadcast"),
            "regressor_type": info.get("regressor_type", cfg["regressor_type"]),
            "val_boundary_fraction": float(val_info.get("boundary_fraction", np.nan)),
            "test_boundary_fraction": float(test_info.get("boundary_fraction", np.nan)),
            "support_regularized": bool(test_info.get("support_regularized", False)),
            "test_mean_abs_support_distance": float(
                test_info.get("mean_abs_support_distance", np.nan)
            ),
            "test_median_abs_support_distance": float(
                test_info.get("median_abs_support_distance", np.nan)
            ),
            "test_mean_behavior_dose": float(test_info.get("mean_behavior_dose", np.nan)),
            "test_mean_predicted_dose": float(test_info.get("mean_predicted_dose", np.nan)),
            "test_predicted_dose_min": float(test_info.get("predicted_dose_min", np.nan)),
            "test_predicted_dose_max": float(test_info.get("predicted_dose_max", np.nan)),
            "test_q_score_mean_selected": float(
                test_info.get("q_score_mean_selected", np.nan)
            ),
            "test_penalty_mean_selected": float(
                test_info.get("penalty_mean_selected", np.nan)
            ),
            "test_pred_dose_distribution": json.dumps(
                test_info.get("pred_dose_distribution", {}), sort_keys=True
            ),
        }
        return val_pred, test_pred, meta

    raise ValueError(f"unknown method {method}")
