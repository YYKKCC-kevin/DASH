import os

import matplotlib

matplotlib.use("Agg")
import numpy as np

from real_data_ope import (
    build_ope_step_dataframe,
    fit_behavior_dose_model,
    infer_state_feature_cols,
    run_ope_suite,
)
from run_boostrap_trials import (
    BOOTSTRAP_SEED_BASE,
    MAIN_THRESHOLD,
    MATCH_THRESHOLDS,
    OPE_P_MIN,
    REWARD_SHAPING_CFG,
    bootstrap_train,
    jsonable,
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
from modeling_methods import pick_device, set_all_seeds, train_dc_with_aux_fast3


REAL_DATA_PATH = os.environ.get(
    "DASH_IDR_REAL_DATA",
    "data/real_data/real_data_all_test.pkl",
)
OUT_DIR = os.environ.get(
    "DASH_IDR_BAGGING_OUT",
    "results/real_data/recomputed/bootstrap_bagging_search",
)
RUN_STAGE = "smoke"
TARGET_AUGMENTED_FACTORS = [1, 2, 3, 5]
BAGGING_B_GRID = [1, 5, 10, 20]
SCREENING_SEEDS = [1, 2, 3, 4, 5]
FULL_SEEDS = list(range(1, 31))
SMOKE_SEEDS = [42]
SMOKE_CONFIGS = [(2, 10), (3, 10)]
SELECTION_PREFIX = "val"
AGGREGATION = "median"


def bootstrap_multiplier_arg_from_target_factor(target_augmented_factor):
    # bootstrap_augment_patient_dict uses the additive convention:
    # total trajectories ~= original + multiplier * original.
    return max(0, int(target_augmented_factor) - 1)


def aggregate_predictions(prediction_list, data_eval, aggregation=AGGREGATION):
    if not prediction_list:
        raise ValueError("prediction_list is empty")
    out = {}
    for pid, windows in data_eval.items():
        out[pid] = []
        for j, window in enumerate(windows):
            T = int(np.asarray(window["drug_dosage"]).reshape(-1).shape[0])
            chunks = []
            for pred in prediction_list:
                arr = np.asarray(pred[pid][j], dtype=float).reshape(-1)
                if arr.shape[0] != T:
                    raise ValueError(f"prediction length mismatch at patient={pid}, window={j}")
                chunks.append(arr)
            stack = np.vstack(chunks)
            if aggregation == "mean":
                agg = np.mean(stack, axis=0)
            elif aggregation == "median":
                agg = np.median(stack, axis=0)
            else:
                raise ValueError("aggregation must be 'median' or 'mean'")
            out[pid].append(np.clip(agg.astype(float), 0.0, 5.0))
    return out


def assert_prediction_coverage(predictions, data_eval):
    for pid, windows in data_eval.items():
        if pid not in predictions:
            raise ValueError(f"missing predictions for patient {pid}")
        if len(predictions[pid]) < len(windows):
            raise ValueError(f"missing windows for patient {pid}")
        for j, window in enumerate(windows):
            n_obs = len(np.asarray(window["drug_dosage"]).reshape(-1))
            n_pred = len(np.asarray(predictions[pid][j]).reshape(-1))
            if n_obs != n_pred:
                raise ValueError(f"prediction length mismatch patient={pid}, window={j}: {n_pred} vs {n_obs}")


def train_reward_shaping_bagged_models(
    train_std,
    window_num,
    seed,
    target_augmented_factor,
    bagging_B,
    device,
):
    bootstrap_arg = bootstrap_multiplier_arg_from_target_factor(target_augmented_factor)
    prepared, aux_meta = prepare_aux_reward_for_method(
        train_std,
        "rewards_2waynew",
        aux_reward_type="primary_calibrated",
        ridge_alpha=1.0,
        temperature=1.0,
    )
    cfg = {
        k: v
        for k, v in REWARD_SHAPING_CFG.items()
        if k != "bootstrap_multiplier"
    }

    policies = []
    augmented_factors = []
    n_augmented = []
    n_original = len(train_std)

    for b in range(int(bagging_B)):
        bag_seed = BOOTSTRAP_SEED_BASE + int(seed) * 10000 + int(target_augmented_factor) * 1000 + int(bagging_B) * 100 + b
        set_all_seeds(bag_seed)
        fit_train, boot_meta = bootstrap_train(prepared, bootstrap_arg, bag_seed)
        n0 = int(boot_meta["n_original_train_patients"])
        n_aug = int(boot_meta["n_augmented_train_trajectories"])
        augmented_factors.append(float(n_aug / max(1, n0)))
        n_augmented.append(n_aug)
        policy, _qw = train_dc_with_aux_fast3(
            fit_train,
            window_num=window_num,
            device=device,
            upper=5.0,
            **cfg,
        )
        policies.append(policy)

    meta = {
        **aux_meta,
        "target_augmented_factor": int(target_augmented_factor),
        "bootstrap_multiplier_arg": int(bootstrap_arg),
        "n_original_train_patients": int(n_original),
        "n_augmented_train_patient_trajectories": float(np.mean(n_augmented)) if n_augmented else n_original,
        "augmented_train_factor": float(np.mean(augmented_factors)) if augmented_factors else 1.0,
        "bagging_B": int(bagging_B),
        "aggregation": AGGREGATION,
    }
    return policies, meta


def predict_bagged_models(policies, data_eval, window_num, device, aggregation=AGGREGATION):
    pred_list = [predict_with_model(data_eval, policy, window_num, device) for policy in policies]
    predictions = aggregate_predictions(pred_list, data_eval, aggregation=aggregation)
    assert_prediction_coverage(predictions, data_eval)
    return predictions
