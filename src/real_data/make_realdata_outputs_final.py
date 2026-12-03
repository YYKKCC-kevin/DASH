import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np

from analyze_real_data import predict_with_svr
from real_data_ope import (
    behavior_model_diagnostics,
    build_ope_step_dataframe,
    fit_behavior_dose_model,
    infer_state_feature_cols,
    predict_observed_action_propensity,
    run_ope_suite,
)
from reward_shaping_bootstrap_bagging_search import (
    bootstrap_multiplier_arg_from_target_factor,
    predict_bagged_models,
    train_reward_shaping_bagged_models,
)
from run_boostrap_trials import (
    BOOTSTRAP_SEED_BASE,
    BROADCAST_QREG_CFG,
    GRID_SAL_CFG,
    GRID_SOWL_CFG,
    METHOD_LABELS,
    METHOD_ORDER,
    OPE_P_MIN,
    REWARD_SHAPING_CFG,
    train_predict_method,
)
from run_real_data_analysis import (
    _original_patient_id_set,
    _summary_row_from_weighted_info,
    assert_no_patient_leakage,
    build_dict_new,
    convert_data_format,
    split_train_val_test_by_patient,
    standardize_train_val_test_from_train,
    summarize_single_test_weighted_reward,
)
from modeling_methods import pick_device, set_all_seeds


OUT_DIR = os.environ.get("REALDATA_OUT_DIR", "results/real_data")
REAL_DATA_PATH = os.environ.get(
    "DASH_IDR_REAL_DATA",
    "data/real_data/real_data_all_test.pkl",
)
SEED_START = int(os.environ.get("REALDATA_SEED_START", "40"))
SEED_COUNT = int(os.environ.get("REALDATA_SEED_COUNT", "30"))
SEEDS = list(range(SEED_START, SEED_START + SEED_COUNT))
BOXPLOT_TRIM_EACH_SIDE = int(os.environ.get("REALDATA_BOXPLOT_TRIM_EACH_SIDE", "2"))
MAIN_METHODS = [
    "Reward Shaping",
    "Window NN",
    "Aux NN",
    "Window-SVR",
    "Grid-SOWL",
    "Grid-SAL",
    "Broadcast Q-reg",
]
METHOD_KEYS = [
    "rewards_2waynew",
    "rewards_est",
    "aux_only",
    "rewards_svr",
    "grid_sowl",
    "grid_sal",
    "broadcast_qreg",
]
METHOD_KEY_TO_LABEL = {
    "rewards_2waynew": "Reward Shaping",
    "rewards_est": "Window NN",
    "aux_only": "Aux NN",
    "rewards_svr": "Window-SVR",
    "grid_sowl": "Grid-SOWL",
    "grid_sal": "Grid-SAL",
    "broadcast_qreg": "Broadcast Q-reg",
}
LABEL_TO_KEY = {v: k for k, v in METHOD_KEY_TO_LABEL.items()}
PLOT_LABELS = {
    "Window NN": "Window only",
    "Aux NN": "Aux only",
}
MATCH_THRESHOLDS = [0.6, 0.7, 0.8, 0.9]
MAIN_MATCH_THRESHOLD = 0.8
KERNEL_BANDWIDTHS = [1.0, 1.5, 2.0]
TRUNCATION_GRID = [None, 5, 10, 20, 50]
MAIN_KERNEL_BANDWIDTH = 1.5
RS_TARGET_AUGMENTED_FACTOR = 3
RS_BAGGING_B = 1
RS_AGGREGATION = "median"


def prediction_coverage_check(predictions, data_eval, method):
    for pid, windows in data_eval.items():
        if pid not in predictions:
            raise ValueError(f"{method}: missing patient {pid}")
        if len(predictions[pid]) < len(windows):
            raise ValueError(f"{method}: missing windows for patient {pid}")
        for j, window in enumerate(windows):
            n_obs = len(np.asarray(window["drug_dosage"]).reshape(-1))
            n_pred = len(np.asarray(predictions[pid][j]).reshape(-1))
            if n_obs != n_pred:
                raise ValueError(f"{method}: length mismatch patient={pid} window={j}: {n_pred} vs {n_obs}")


def train_reward_shaping_predictions(train_std, test_std, window_num, seed, device):
    start = time.perf_counter()
    policies, meta = train_reward_shaping_bagged_models(
        train_std,
        window_num,
        seed,
        RS_TARGET_AUGMENTED_FACTOR,
        RS_BAGGING_B,
        device,
    )
    predictions = predict_bagged_models(
        policies,
        test_std,
        window_num,
        device,
        aggregation=RS_AGGREGATION,
    )
    runtime = time.perf_counter() - start
    meta = dict(meta)
    meta["runtime_seconds"] = float(runtime)
    return predictions, meta
