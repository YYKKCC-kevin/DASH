from sklearn.model_selection import train_test_split


def split_train_validation_data(data, val_ratio=0.0, split_seed=None):
    """Patient-level train/validation split helper for simulation-model imports."""
    if val_ratio is None or float(val_ratio) <= 0.0 or len(data) <= 1:
        return data, {}
    pids = list(data.keys())
    train_ids, val_ids = train_test_split(
        pids,
        test_size=float(val_ratio),
        random_state=split_seed,
    )
    return {pid: data[pid] for pid in train_ids}, {pid: data[pid] for pid in val_ids}
