#!/usr/bin/env python3
"""Shared evaluation protocol: patient-level splits, training-only preprocessing and learner calls.

The arm "fair" (training-only preprocessing, categorical encoding, no augmentation) is the one used in the paper."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SRC = REPO / "src/real_data"
sys.path.insert(0, str(SRC))
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dash-mpl")
import torch
import run_boostrap_trials as trials
import make_realdata_outputs_final as original
from run_real_data_analysis import (build_dict_new, convert_data_format,
    split_train_val_test_by_patient, standardize_train_val_test_from_train,
    assert_no_patient_leakage)
from real_data_ope import (build_ope_step_dataframe, infer_state_feature_cols,
    fit_behavior_dose_model, predict_observed_action_propensity,
    estimate_kernelized_snipw_value)
from reward_preprocessing import (AUX_KEYS, retained_cohort, aligned_cohort, fit_preprocessor,
    transform_data, encode_categories, bootstrap_ratio_scores)

METHODS = ["rewards_2waynew", "rewards_est", "aux_only", "rewards_svr", "grid_sowl", "broadcast_qreg"]
CONFIG_NAMES = ["REWARD_SHAPING_CFG", "WINDOW_NN_CFG", "AUX_NN_CFG", "WINDOW_SVR_CFG", "GRID_SOWL_CFG", "GRID_SAL_CFG", "BROADCAST_QREG_CFG"]
BASE_CONFIGS = {k: deepcopy(getattr(trials, k)) for k in CONFIG_NAMES}
DATA_SHA = "3763af2bf9f76a1bc1662dc52d5756009514cb66e03644a3ef81928ade62fc50"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_arm(arm):
    for name, saved in BASE_CONFIGS.items():
        cfg = getattr(trials, name)
        cfg.clear()
        cfg.update(deepcopy(saved))
        if arm == "fair":
            cfg["bootstrap_multiplier"] = 0
    original.RS_TARGET_AUGMENTED_FACTOR = 1 if arm == "fair" else 3
