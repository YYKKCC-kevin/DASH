"""Shared helpers for training data partitioning and device caching."""

from __future__ import annotations

from collections.abc import Mapping

from sklearn.model_selection import train_test_split


def split_train_validation_data(
    data: Mapping,
    val_ratio: float = 0.2,
    split_seed: int | None = None,
) -> tuple[dict, dict]:
    """Split patient-level trajectories into train/validation dictionaries.

    Parameters
    ----------
    data:
        Patient dict keyed by id.
    val_ratio:
        Fraction of patients used for validation.  If <= 0, no split.
    split_seed:
        Random seed for `train_test_split`; keep `None` for default deterministic
        split behaviour.
    """
    if data is None:
        return {}, {}

    n_patients = len(data)
    if n_patients < 3 or val_ratio <= 0 or val_ratio >= 1:
        return dict(data), {}

    patient_ids = list(data.keys())
    # Use sklearn's splitter when enough samples exist; otherwise keep full-train.
    try:
        train_ids, val_ids = train_test_split(
            patient_ids,
            test_size=val_ratio,
            random_state=split_seed,
        )
    except Exception:
        return dict(data), {}

    if not train_ids or not val_ids:
        return dict(data), {}

    train_data = {pid: data[pid] for pid in train_ids}
    val_data = {pid: data[pid] for pid in val_ids}
    return train_data, val_data
