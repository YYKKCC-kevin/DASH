import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
try:
    import sys
    
    pass
except:
    pass

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def standardize_state_features(data_dict, feature_cols=None):
    all_states = []
    state_lengths = {}  # {pid: {window_idx: length}}
    
    for pid in data_dict.keys():
        state_lengths[pid] = {}
        for window_idx, window_data in enumerate(data_dict[pid]):
            state = np.array(window_data['state'])
            all_states.append(state)
            state_lengths[pid][window_idx] = len(state)
    
    all_states = np.vstack(all_states)
    state_dim = all_states.shape[1]
    
    if feature_cols is None:
        feature_cols = list(range(state_dim - 4, state_dim))
    else:
        feature_cols = [int(col) for col in feature_cols]
    
    scalers = {}
    for col_idx in feature_cols:
        scaler = StandardScaler()
        scaler.fit(all_states[:, col_idx].reshape(-1, 1))
        scalers[col_idx] = scaler
    
    data_dict_standardized = {}
    state_idx = 0
    
    for pid in data_dict.keys():
        data_dict_standardized[pid] = []
        for window_idx, window_data in enumerate(data_dict[pid]):
            standardized_window = window_data.copy()
            state = np.array(window_data['state']).copy()
            
            for col_idx in feature_cols:
                state[:, col_idx] = scalers[col_idx].transform(
                    state[:, col_idx].reshape(-1, 1)
                ).flatten()
            
            standardized_window['state'] = state
            data_dict_standardized[pid].append(standardized_window)
            state_idx += state_lengths[pid][window_idx]
    
    return data_dict_standardized, scalers


def convert_data_format(real_data_dict):
    def _to_float_list(seq):
        out = []
        for x in seq:
            arr = np.asarray(x, dtype=float).ravel()
            if arr.size == 0:
                out.append(np.nan)
            else:
                out.append(float(arr[0]))
        return out

    def _fix_state_rows(state):
        if state is None:
            return []
        if isinstance(state, (list, tuple, np.ndarray)) and len(state) > 0:
            first = state[0]
            if not isinstance(first, (list, tuple, np.ndarray)):
                state = [state]
        else:
            return []

        rows = []
        for step in state:
            arr = np.asarray(step, dtype=float).ravel()
            if arr.size > 0:
                rows.append(arr.tolist())

        if not rows:
            return []

        lens = [len(r) for r in rows]
        target_dim = max(set(lens), key=lens.count)
        rows = [r for r in rows if len(r) == target_dim]
        return rows

    converted_data = {}
    
    for pid, windows in real_data_dict.items():
        converted_data[pid] = []
        for window in windows:
            drug_dosage = np.asarray(window['drug_dosage'], dtype=float).ravel().tolist()
            reward2 = _to_float_list(window.get('reward2', []))
            state = _fix_state_rows(window.get('state', []))

            if len(state) == 0:
                continue
            L = min(len(drug_dosage), len(reward2), len(state))
            if L == 0:
                continue

            converted_window = {
                'value_diff': float(window['value_diff']),
                'drug_dosage': np.array(drug_dosage[:L], dtype=float),
                'reward2': np.array(reward2[:L], dtype=float),
                'state': np.array(state[:L], dtype=float)
            }
            converted_data[pid].append(converted_window)
    
    return converted_data


def predict_with_model(data, model, window_num, device, lower=0.0, upper=5.0):
    predictions = {}
    model = model.to(device).eval()
    
    with torch.no_grad():
        for pid, windows in data.items():
            predictions[pid] = []
            for j, window in enumerate(windows):
                states = torch.tensor(window['state'], dtype=torch.float32, device=device)
                window_idx = min(j, window_num - 1)
                doses = model(window_idx, states).cpu().numpy()
                doses = np.clip(doses, lower, upper)
                predictions[pid].append(doses)
    
    return predictions


def predict_with_svr(data, svr_models, window_num):
    predictions = {}
    
    for pid, windows in data.items():
        predictions[pid] = []
        for j, window in enumerate(windows):
            states = np.array(window['state'])
            window_idx = min(j, window_num - 1)
            if window_idx in svr_models:
                doses = svr_models[window_idx].predict(states)
                doses = np.clip(doses, 0.0, 5.0)
            else:
                doses = np.full(len(states), 2.5)
            predictions[pid].append(doses)
    
    return predictions


def collect_all_actions(data, predictions_dict):
    observed_actions = []
    predicted_actions_dict = {method: [] for method in predictions_dict.keys()}
    
    for pid in data.keys():
        for window_idx, window in enumerate(data[pid]):
            observed_actions.extend(window['drug_dosage'].tolist())
            
            for method, pred in predictions_dict.items():
                if pid in pred and window_idx < len(pred[pid]):
                    predicted_actions_dict[method].extend(pred[pid][window_idx].tolist())
    
    return np.array(observed_actions), predicted_actions_dict


def plot_action_distributions(observed_actions, predicted_actions_dict, save_path=None):
    valid_methods = {k: v for k, v in predicted_actions_dict.items() if len(v) > 0}
    n_methods = len(valid_methods)
    
    if n_methods == 0:
        print("Warning: no valid predictions to plot")
        return
    
    n_cols = 3
    n_rows = (n_methods + 2) // n_cols  # +1 for observed, +1 for rounding
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    axes[0].hist(observed_actions, bins=50, alpha=0.7, color='black', edgecolor='black', label='Observed')
    axes[0].set_title('Observed Actions (drug_dosage)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Dosage')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    method_names = {
        'rewards_2waynew': 'Reward-Shaping\n(train_dc_with_aux_fast)',
        'rewards_est': 'Window Reward Only\n(dc_algorithm_hete_nn_fast)',
        'aux_only': 'Aux Reward Only\n(train_dc_aux_only)',
        'rewards_svr': 'Window Reward SVR\n(train_dc_svr_only)',
        'rewards_auxsvr': 'Aux Reward SVR\n(train_aux_dc_svr_only)'
    }
    
    for idx, (method, pred_actions) in enumerate(valid_methods.items(), 1):
        if idx >= len(axes):
            break
        axes[idx].hist(pred_actions, bins=50, alpha=0.7, color='blue', 
                      edgecolor='blue', label='Predicted')
        axes[idx].hist(observed_actions, bins=50, alpha=0.5, color='red', 
                      edgecolor='red', label='Observed')
        method_name = method_names.get(method, method)
        axes[idx].set_title(method_name, fontsize=10, fontweight='bold')
        axes[idx].set_xlabel('Dosage')
        axes[idx].set_ylabel('Frequency')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    for idx in range(n_methods + 1, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()
