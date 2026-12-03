#!/usr/bin/env python3
"""Behavior cloning reference: predicts the recorded dose without using outcomes."""
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olearning as r19  # noqa: E402
import split_prep as r21  # noqa: E402

r18, r17, r13, r11, rcr = r19.r18, r19.r17, r19.r13, r19.r11, r19.rcr
ARM = "fair"
GRIDS = {
    "BC-logit": [dict(C=c) for c in (.01, .1, 1., 10.)],
    "BC-gbm": [dict(max_depth=d, learning_rate=l) for d in (2, 3, None) for l in (.05, .1)],
}


def make(name, hp):
    if name == "BC-logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], max_iter=5000))
    return HistGradientBoostingClassifier(random_state=0, **hp)


def proba6(model, X):
    P = np.full((len(X), 6), 1e-6)
    P[:, model.classes_.astype(int)] = np.maximum(model.predict_proba(X), 1e-6)
    return P / P.sum(1, keepdims=True)
