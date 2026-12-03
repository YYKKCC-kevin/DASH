from contextlib import nullcontext
import os
import random
from copy import deepcopy

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR

# TensorFlow is intentionally not imported here.
# It is unused in this module, and importing it eagerly can interfere with
# concurrent CUDA initialization when multiple simulation workers start at once.
tf = None

import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
from modeling_helpers import split_train_validation_data

DC_SIGMOID_SCALE = 50.0
DC_SIGMOID_CLIP = 20.0
SMOOTH_BARTLETT_ETA = 5.0
SMOOTH_BARTLETT_EPSILON = 0.05


def set_global_seed(seed: int, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = False

    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        try:
            torch.set_deterministic_debug_mode("warn")
        except Exception:
            pass

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _sigmoid_indicator(
    residual: torch.Tensor,
    phi_n: float,
    scale: float = DC_SIGMOID_SCALE,
) -> torch.Tensor:
    delta = (residual.float() - float(phi_n)) * float(scale)
    return torch.sigmoid(torch.clamp(delta, -DC_SIGMOID_CLIP, DC_SIGMOID_CLIP))


    
    


# Avoid probing CUDA at import time. Runtime code should resolve the device
# through pick_device() when a model actually needs to move onto hardware.
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


def _model_l2_penalty(model):
    total = torch.tensor(0.0, device=next(model.parameters()).device)
    for param in model.parameters():
        total = total + torch.sum(param * param)
    return total

def pack_window_rewards_for_patient_loss(data, window_num, device, reward_override=None):
    """Pack window-only samples with weights matching 1/n sum_i sum_j omega_ij/n_ij sum_t."""
    caches = []
    n_patients = max(1, len(data))
    pids = list(data.keys())

    for j in range(window_num):
        Xs, As, Ws = [], [], []
        for pid in pids:
            if len(data[pid]) <= j:
                continue
            entry = data[pid][j]
            X = np.asarray(entry["state"], dtype=float)
            A = np.asarray(entry["drug_dosage"], dtype=float)
            n_ij = int(len(A))
            if n_ij == 0:
                continue
            if reward_override is None:
                omega = float(entry["value_diff"])
            elif (pid, j) in reward_override:
                omega = float(reward_override[(pid, j)])
            else:
                omega = float(entry["value_diff"])
            Xs.append(X)
            As.append(A)
            Ws.append(np.full(n_ij, omega / (n_patients * n_ij), dtype=np.float32))

        if not Xs:
            caches.append(None)
            continue
        X = torch.tensor(np.vstack(Xs), dtype=torch.float32, device=device)
        A = torch.tensor(np.concatenate(As), dtype=torch.float32, device=device)
        W = torch.tensor(np.concatenate(Ws), dtype=torch.float32, device=device)
        caches.append((X, A, W))
    return caches

def _patient_total_steps(data, window_num):
    totals = {}
    for pid, windows in data.items():
        total = 0
        for entry in windows[:window_num]:
            total += int(len(np.asarray(entry["drug_dosage"])))
        totals[pid] = max(1, total)
    return totals

def pack_aux_rewards_for_patient_loss(data, window_num, device, reward_choose="aux"):
    """Pack step rewards with weights matching 1/n sum_i 1/T_i sum_{j,t}."""
    caches = []
    n_patients = max(1, len(data))
    total_steps = _patient_total_steps(data, window_num)

    for j in range(window_num):
        Xs, As, Rs, Ws = [], [], [], []
        for pid in data.keys():
            if j >= len(data[pid]):
                continue
            S = np.asarray(data[pid][j]["state"], dtype=float)
            A = np.asarray(data[pid][j]["drug_dosage"], dtype=float)
            if reward_choose == "aux":
                R = np.asarray(data[pid][j]["reward2"], dtype=float)
            else:
                R = np.asarray(data[pid][j]["reward"], dtype=float)
            n_ij = int(len(A))
            if n_ij == 0:
                continue
            Xs.append(S)
            As.append(A)
            Rs.append(R)
            Ws.append(np.full(n_ij, 1.0 / (n_patients * total_steps[pid]), dtype=np.float32))
        if not Xs:
            caches.append(None)
            continue
        X = torch.tensor(np.vstack(Xs), dtype=torch.float32, device=device)
        A = torch.tensor(np.concatenate(As), dtype=torch.float32, device=device)
        R = torch.tensor(np.concatenate(Rs), dtype=torch.float32, device=device)
        W = torch.tensor(np.concatenate(Ws), dtype=torch.float32, device=device)
        caches.append((X, A, R, W))
    return caches

# -------------------------
# -------------------------

def pick_device(device=None):
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def smooth_bartlett_loss(
    action,
    pred,
    phi,
    eta=SMOOTH_BARTLETT_ETA,
    tau=0.0,
    epsilon=SMOOTH_BARTLETT_EPSILON,
):
    """Smooth clipped loss with a small linear component near the origin."""
    eta = float(os.environ.get("SMOOTH_BARTLETT_ETA", eta))
    epsilon = float(os.environ.get("SMOOTH_BARTLETT_EPSILON", epsilon))
    phi_t = torch.as_tensor(phi, dtype=pred.dtype, device=pred.device)
    eta_t = torch.as_tensor(eta, dtype=pred.dtype, device=pred.device)
    eps_t = torch.as_tensor(epsilon, dtype=pred.dtype, device=pred.device)

    err = action - pred
    if tau is not None and tau > 0:
        tau_t = torch.as_tensor(tau, dtype=pred.dtype, device=pred.device)
        delta = torch.sqrt(err.pow(2) + tau_t.pow(2)) - tau_t
    else:
        delta = torch.abs(err)

    s = delta / phi_t
    c_eta = (F.softplus(eta_t) - F.softplus(eta_t * (1.0 - s))) / eta_t
    return (eps_t * s + (1.0 - eps_t) * c_eta) / phi_t

def _smooth_diag_enabled():
    return os.environ.get("SMOOTH_BARTLETT_DIAG", "0") == "1"

def _smooth_diag_every(default=50):
    try:
        return max(1, int(os.environ.get("SMOOTH_BARTLETT_DIAG_EVERY", default)))
    except ValueError:
        return default

def _policy_grad_norm(parameters):
    total_sq = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        grad = param.grad.detach()
        total_sq += float(torch.sum(grad * grad).cpu())
    return total_sq ** 0.5

def _delta_summary(delta, phi):
    flat = delta.detach().reshape(-1)
    if flat.numel() == 0:
        return {"delta_mean": float("nan"), "delta_median": float("nan"), "inside_rate": float("nan")}
    return {
        "delta_mean": float(flat.mean().cpu()),
        "delta_median": float(flat.median().cpu()),
        "inside_rate": float((flat < float(phi)).float().mean().cpu()),
    }

def _print_policy_diag(label, epoch, loss_value, grad_norm, stats):
    loss_str = "nan" if loss_value is None else f"{loss_value:.6f}"
    grad_str = "nan" if grad_norm is None else f"{grad_norm:.6e}"
    print(
        f"[diag:{label} ep={epoch:03d}] "
        f"loss={loss_str} grad_norm={grad_str} "
        f"delta_mean={stats['delta_mean']:.6f} "
        f"delta_median={stats['delta_median']:.6f} "
        f"inside_rate={stats['inside_rate']:.4f}"
    )

@torch.no_grad()
def _flat_cache_delta_stats(policy, caches, phi):
    chunks = []
    for j, pack in enumerate(caches):
        if pack is None:
            continue
        X, A = pack[0], pack[1]
        mu = policy(j, X)
        chunks.append((A - mu).abs().reshape(-1))
    if not chunks:
        return _delta_summary(torch.empty(0), phi)
    return _delta_summary(torch.cat(chunks), phi)

def dc_algorithm_hete_nn_fast(
    data,
    phi_n, lambda_n,
    true_theta=None,
    window_num=3, tol=1e-8, max_iter=300, lr=5e-3,
    link="sigmoid", hidden=(64, 64), dmax=5.0,
    weight_decay=1e-4, device=None, max_grad_norm=None, print_every=10,
    use_compile=False, policy_init=None,
    use_amp=False,
    patience=10,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
    verbose=False,
    reward_override=None,
):
    device = device or (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )

    fv = next(iter(data.values()))
    d  = len(fv[0]["state"][0])

    model = WindowedDoseNet(window_num, d, hidden=hidden, dmax=dmax, link=link).to(device)
    if policy_init is not None:
        model.load_state_dict(policy_init, strict=False)

    if use_compile and device.type == "cuda":
        try:
            model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
        except Exception:
            pass

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    del true_theta, use_amp, train_val_ratio, train_val_seed

    cache = pack_window_rewards_for_patient_loss(
        data, window_num, device, reward_override=reward_override
    )

    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    wait = 0
    losses = []
    diag_enabled = _smooth_diag_enabled()
    diag_every = _smooth_diag_every(print_every)
    if diag_enabled:
        _print_policy_diag(
            "window_only",
            0,
            None,
            None,
            _flat_cache_delta_stats(model, cache, phi_n),
        )

    def loss_fn():
        tot = torch.tensor(0.0, device=device)
        for j, pack in enumerate(cache):
            if pack is None:
                continue
            X, A, W = pack
            mu = model(j, X)
            term = smooth_bartlett_loss(A, mu, phi_n, eta=SMOOTH_BARTLETT_ETA)
            tot = tot + (W * term).sum()
        if lambda_n != 0:
            tot = tot + 0.5 * lambda_n * _model_l2_penalty(model)
        return tot

    for t in range(max_iter):
        optimizer.zero_grad(set_to_none=True)
        with nullcontext():
            loss = loss_fn()
        loss.backward()
        grad_norm = _policy_grad_norm(model.parameters()) if diag_enabled else None
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        val = float(loss.detach().cpu())
        losses.append(val)
        if verbose and ((t % print_every == 0) or (t < 5)):
            print(f"[{t+1:03d}] loss={val:.6f}")
        if diag_enabled and (t == 0 or (t + 1) % diag_every == 0):
            _print_policy_diag(
                "window_only",
                t + 1,
                val,
                grad_norm,
                _flat_cache_delta_stats(model, cache, phi_n),
            )

        if val + 1e-12 < best_loss:
            best_loss = val
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print("Early stopping.")
                break

        if t > 0 and abs(losses[-1] - losses[-2]) < tol:
            if verbose:
                print("Converged by tol.")
            break

    model.load_state_dict(best_state)
    return model, losses

def transition_many(
    S,
    A,
    upper=5.0,
    rng=None,
    batch=256,
    max_tries=50,
    discrete: bool = True,
):
    rng = np.random.default_rng() if rng is None else rng
    S = np.asarray(S, dtype=float)
    A = np.asarray(A, dtype=float)
    N, D = S.shape

    S01 = (S + 1.0) / 2.0
    if discrete:
        a_eff = np.round(A).astype(int) + 1.0
    else:
        a_eff = np.asarray(A, dtype=float)

    out = np.empty_like(S01)
    done = np.zeros(N, dtype=bool)

    v_all = S01 * (a_eff[:, None] + 1.0) + (a_eff[:, None] / D)  # [N,D]

    tries = 0
    while not np.all(done) and tries < max_tries:
        idx = np.where(~done)[0]
        m = idx.size
        props = rng.random((batch, m, D))
        numer = np.exp(-props) * v_all[idx][None, :, :]          # [batch,m,D]
        numer = numer.sum(axis=2)                                 # [batch,m]
        denom = props.sum(axis=2) * (a_eff[idx][None, :] + 1.0) + a_eff[idx][None, :]
        alpha = np.minimum(1.0, numer / denom)
        u = rng.random((batch, m))
        mask = (u <= alpha)                                       # [batch,m]

        any_true = mask.any(axis=0)
        if any_true.any():
            first_idx = mask.argmax(axis=0)
            cols = np.where(any_true)[0]
            rows = first_idx[cols]
            out[idx[cols]] = props[rows, cols, :]
            done[idx[cols]] = True
        tries += 1

    if not np.all(done):
        idx = np.where(~done)[0]
        props = rng.random((m if (m := idx.size) else 1, D))
        out[idx] = props if m else out[idx]

    return out * 2.0 - 1.0

class DoseMLP(nn.Module):
    def __init__(self, in_dim, hidden=(64,64), dmax=5.0, link='sigmoid'):
        super().__init__()
        layers, last = [], in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
            last = h
        layers += [nn.Linear(last, 1)]
        self.mlp  = nn.Sequential(*layers)
        self.dmax = float(dmax); self.link = link

    def forward(self, x):
        z = self.mlp(x).squeeze(-1)
        if self.link == 'tanh':
            return 0.5 * self.dmax * (torch.tanh(z) + 1.0)
        if self.link == 'arctan':
            return (self.dmax / torch.pi) * (torch.atan(z) + torch.pi / 2)
        if self.link == 'softplus':
            sp = torch.log1p(torch.exp(z))
            return self.dmax * (1.0 - torch.exp(-sp))
        if self.link == 'sin_tanh':
            return 0.5 * self.dmax * (torch.sin(torch.pi/2 * torch.tanh(z)) + 1.0)
        if self.link == 'cub_sigmoid':
            return self.dmax * torch.sigmoid(z**3)
        return self.dmax * torch.sigmoid(z)

class WindowedDoseNet(nn.Module):
    def __init__(self, window_num, in_dim, hidden=(64,64), dmax=5.0, link='sigmoid'):
        super().__init__()
        self.nets = nn.ModuleList([
            DoseMLP(in_dim, hidden=hidden, dmax=dmax, link=link)
            for _ in range(window_num)
        ])
    def forward(self, j, X):   # X:(n,p)
        return self.nets[j](X)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(64, 64), out_dim=1):
        super().__init__()
        layers, last = [], int(in_dim)
        for h in hidden:
            layers += [nn.Linear(last, int(h)), nn.ReLU(inplace=True)]
            last = int(h)
        layers += [nn.Linear(last, int(out_dim))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GridStagePolicyNet(nn.Module):
    """
    Multiclass grid-action policy with one head per (window, stage).
    """
    def __init__(self, window_num, max_steps, in_dim, n_actions, hidden=(64, 64)):
        super().__init__()
        self.window_num = int(window_num)
        self.max_steps = int(max_steps)
        self.n_actions = int(n_actions)
        self.heads = nn.ModuleList([
            nn.ModuleList([MLP(in_dim, hidden, n_actions) for _ in range(self.max_steps)])
            for _ in range(self.window_num)
        ])

    def forward(self, j, t, X):
        j_idx = min(max(int(j), 0), self.window_num - 1)
        t_idx = min(max(int(t), 0), self.max_steps - 1)
        return self.heads[j_idx][t_idx](X)


def make_action_grid(lower=0.0, upper=5.0, grid_step=0.5):
    grid = np.arange(float(lower), float(upper) + 1e-8, float(grid_step))
    return grid.astype(np.float32)


def discretize_to_grid_index(actions, grid):
    actions = np.asarray(actions, dtype=float).reshape(-1)
    grid = np.asarray(grid, dtype=float).reshape(-1)
    idx = np.argmin(np.abs(actions[:, None] - grid[None, :]), axis=1)
    return idx.astype(np.int64)


def pack_grid_policy_rows(data, window_num, action_grid):
    """
    Pack one row per observed decision for grid-policy baselines.
    """
    rows = []
    for pid, windows in data.items():
        del pid
        for j, window in enumerate(windows[:window_num]):
            X = np.asarray(window["state"], dtype=float)
            A = np.asarray(window["drug_dosage"], dtype=float)
            R = float(window["value_diff"])
            T = min(len(A), X.shape[0])
            if T <= 0:
                continue
            A_idx = discretize_to_grid_index(A[:T], action_grid)
            for t in range(T):
                rows.append({
                    "j": int(j),
                    "t": int(t),
                    "x": X[t],
                    "a_idx": int(A_idx[t]),
                    "R": R,
                    "T": int(T),
                })
    return rows


def _nonnegative_reward_weights(rewards):
    weights = np.asarray(rewards, dtype=np.float32)
    if weights.size == 0:
        return weights
    min_reward = float(np.min(weights))
    if min_reward < 0.0:
        weights = weights - min_reward + 1e-6
    if float(np.sum(weights)) <= 0.0:
        weights = np.ones_like(weights, dtype=np.float32)
    return weights.astype(np.float32, copy=False)


def _grid_rows_to_tensors(rows, *, device, weight_mode, normalize_by_T=True, stage_weight_scheme="linear_late"):
    X = np.vstack([row["x"] for row in rows]).astype(np.float32, copy=False)
    J = np.asarray([row["j"] for row in rows], dtype=np.int64)
    T_idx = np.asarray([row["t"] for row in rows], dtype=np.int64)
    A_idx = np.asarray([row["a_idx"] for row in rows], dtype=np.int64)
    window_len = np.asarray([row["T"] for row in rows], dtype=np.float32)
    reward_w = _nonnegative_reward_weights([row["R"] for row in rows])

    if weight_mode == "sowl":
        weights = reward_w / np.maximum(window_len, 1.0) if normalize_by_T else reward_w
    elif weight_mode == "stageaware":
        if stage_weight_scheme == "linear_late":
            stage_pos = T_idx.astype(np.float32) + 1.0
            alpha = 2.0 * stage_pos / (window_len * (window_len + 1.0))
        elif stage_weight_scheme == "uniform":
            alpha = 1.0 / np.maximum(window_len, 1.0)
        else:
            raise ValueError("stage_weight_scheme must be one of {'linear_late', 'uniform'}")
        weights = reward_w * alpha.astype(np.float32, copy=False)
    else:
        raise ValueError("weight_mode must be one of {'sowl', 'stageaware'}")

    if float(np.sum(weights)) <= 0.0:
        weights = np.ones_like(weights, dtype=np.float32)

    return (
        torch.tensor(X, dtype=torch.float32, device=device),
        torch.tensor(J, dtype=torch.long, device=device),
        torch.tensor(T_idx, dtype=torch.long, device=device),
        torch.tensor(A_idx, dtype=torch.long, device=device),
        torch.tensor(weights, dtype=torch.float32, device=device),
    )


def _grid_policy_weighted_ce(model, X, J, T_idx, A_idx, weights):
    loss_num = X.new_tensor(0.0)
    denom = torch.clamp(weights.sum(), min=1e-8)
    for j_value in torch.unique(J).detach().cpu().tolist():
        j_mask = J == int(j_value)
        for t_value in torch.unique(T_idx[j_mask]).detach().cpu().tolist():
            mask = j_mask & (T_idx == int(t_value))
            logits = model(int(j_value), int(t_value), X[mask])
            ce = F.cross_entropy(logits, A_idx[mask], reduction="none")
            loss_num = loss_num + torch.sum(ce * weights[mask])
    return loss_num / denom


def _train_grid_policy_from_rows(
    rows,
    *,
    window_num,
    action_grid,
    hidden,
    lr,
    weight_decay,
    epochs,
    batch_size,
    device,
    patience,
    max_grad_norm,
    verbose,
    weight_mode,
    normalize_by_T=True,
    stage_weight_scheme="linear_late",
):
    if len(rows) == 0:
        raise ValueError("No training rows available for grid-policy baseline.")

    state_dim = int(np.asarray(rows[0]["x"]).reshape(-1).shape[0])
    max_steps = max(1, max(int(row["t"]) for row in rows) + 1)
    model = GridStagePolicyNet(
        window_num=window_num,
        max_steps=max_steps,
        in_dim=state_dim,
        n_actions=len(action_grid),
        hidden=hidden,
    ).to(device)

    X, J, T_idx, A_idx, weights = _grid_rows_to_tensors(
        rows,
        device=device,
        weight_mode=weight_mode,
        normalize_by_T=normalize_by_T,
        stage_weight_scheme=stage_weight_scheme,
    )
    n = int(X.shape[0])
    if batch_size is None:
        batch_size = n
    batch_size = max(1, min(int(batch_size), n))

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = deepcopy(model.state_dict())
    best_loss = float("inf")
    bad_epochs = 0

    for epoch in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_num = 0.0
        epoch_den = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = _grid_policy_weighted_ce(
                model,
                X[idx],
                J[idx],
                T_idx[idx],
                A_idx[idx],
                weights[idx],
            )
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            optimizer.step()
            batch_n = int(idx.numel())
            epoch_num += float(loss.detach().cpu()) * batch_n
            epoch_den += batch_n

        epoch_loss = epoch_num / max(1, epoch_den)
        if epoch_loss < best_loss - 1e-7:
            best_loss = epoch_loss
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % 25 == 0):
            print(f"[{weight_mode}] epoch={epoch} loss={epoch_loss:.6f}")

        if patience is not None and bad_epochs >= int(patience):
            break

    model.load_state_dict(best_state)
    model.eval()
    return model


def train_grid_sowl_full_trajectory(
    data,
    window_num,
    grid_step=0.5,
    hidden=(64, 64),
    lr=1e-3,
    weight_decay=1e-4,
    epochs=200,
    batch_size=None,
    normalize_by_T=True,
    device=None,
    patience=15,
    max_grad_norm=5.0,
    verbose=False,
):
    """
    SOWL-style full-trajectory agreement baseline using weighted CE.
    """
    device = pick_device(device)
    action_grid = make_action_grid(grid_step=grid_step)
    rows = pack_grid_policy_rows(data, window_num, action_grid)
    model = _train_grid_policy_from_rows(
        rows,
        window_num=window_num,
        action_grid=action_grid,
        hidden=hidden,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
        patience=patience,
        max_grad_norm=max_grad_norm,
        verbose=verbose,
        weight_mode="sowl",
        normalize_by_T=normalize_by_T,
    )
    return model, action_grid


@torch.no_grad()
def predict_grid_policy(data_eval, model, action_grid, window_num, device=None):
    """
    Return {pid: [array_of_predicted_actions_for_window_0, ...]}.
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
    model = model.to(device).eval()
    action_grid = np.asarray(action_grid, dtype=np.float32)
    preds = {}
    for pid, windows in data_eval.items():
        preds[pid] = []
        for j, window in enumerate(windows[:window_num]):
            S = np.asarray(window["state"], dtype=np.float32)
            pred_actions = []
            for t_idx in range(S.shape[0]):
                X = torch.tensor(S[t_idx:t_idx + 1], dtype=torch.float32, device=device)
                logits = model(j, t_idx, X)
                action_idx = int(torch.argmax(logits, dim=1).item())
                pred_actions.append(float(action_grid[action_idx]))
            preds[pid].append(np.asarray(pred_actions, dtype=float))
    return preds


def compute_grid_policy_match_diagnostics(data_eval, pred_grid, action_grid, window_num):
    step_matches = 0
    total_steps = 0
    full_matches = 0
    total_windows = 0
    for pid, windows in data_eval.items():
        pred_windows = pred_grid.get(pid, [])
        for j, window in enumerate(windows[:window_num]):
            if j >= len(pred_windows):
                continue
            observed = np.asarray(window["drug_dosage"], dtype=float)
            pred = np.asarray(pred_windows[j], dtype=float)
            T = min(len(observed), len(pred))
            if T <= 0:
                continue
            obs_idx = discretize_to_grid_index(observed[:T], action_grid)
            pred_idx = discretize_to_grid_index(pred[:T], action_grid)
            matches = obs_idx == pred_idx
            step_matches += int(np.sum(matches))
            total_steps += int(T)
            full_matches += int(bool(np.all(matches)))
            total_windows += 1
    return {
        "stagewise_match_rate": float(step_matches / total_steps) if total_steps else float("nan"),
        "trajectory_full_match_rate": float(full_matches / total_windows) if total_windows else float("nan"),
    }


def make_dose_grid(lower=0.0, upper=5.0, grid_step=0.5):
    return np.arange(float(lower), float(upper) + 1e-9, float(grid_step), dtype=float)


def action_to_grid_index(action, grid_values):
    action = np.asarray(action, dtype=float)
    grid_values = np.asarray(grid_values, dtype=float)
    idx = np.abs(action[..., None] - grid_values[None, ...]).argmin(axis=-1)
    return idx.astype(int)


def grid_index_to_action(index, grid_values):
    return np.asarray(grid_values, dtype=float)[np.asarray(index, dtype=int)]


def append_window_step_features(state, window_index, step_index, window_num, n_steps):
    """
    Append simple stage information (j/W, t/T) to the observed state.
    """
    j_feat = float(window_index) / max(float(window_num - 1), 1.0)
    t_feat = float(step_index + 1) / max(float(n_steps), 1.0)
    return np.concatenate([np.asarray(state, dtype=float), [j_feat, t_feat]])


class GridPolicyClassifier(nn.Module):
    def __init__(self, in_dim, n_actions, hidden=(32, 32)):
        super().__init__()
        layers = []
        last = int(in_dim)
        for h in hidden:
            layers += [nn.Linear(last, int(h)), nn.ReLU()]
            last = int(h)
        layers += [nn.Linear(last, int(n_actions))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fit_centered_softplus_reward_weight_params(window_rewards, tau_R=1.0):
    r = np.asarray(window_rewards, dtype=float)
    mu = float(np.mean(r)) if r.size else 0.0
    sd = float(np.std(r) + 1e-8) if r.size else 1.0
    return {"mu": mu, "sd": sd, "tau_R": float(tau_R)}


def centered_softplus_weights(window_rewards, params):
    r = np.asarray(window_rewards, dtype=float)
    z = (r - params["mu"]) / (params["tau_R"] * params["sd"] + 1e-8)
    w = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
    mean_w = float(np.mean(w)) if w.size and float(np.mean(w)) > 0 else 1.0
    return w / mean_w


def _fit_grid_window_weight_map(data, window_num, tau_R=1.0):
    window_rewards = []
    window_keys = []
    for pid, windows in data.items():
        for j, win in enumerate(windows[:window_num]):
            window_rewards.append(float(win["value_diff"]))
            window_keys.append((pid, j))
    weight_params = fit_centered_softplus_reward_weight_params(window_rewards, tau_R=tau_R)
    window_weights = centered_softplus_weights(window_rewards, weight_params)
    return {key: float(w) for key, w in zip(window_keys, window_weights)}, weight_params


def _pack_shared_grid_classifier_rows(
    data,
    window_num,
    grid_values,
    *,
    baseline_kind,
    tau_R=1.0,
):
    weight_map, weight_params = _fit_grid_window_weight_map(data, window_num, tau_R=tau_R)
    X_rows, y_rows, w_rows = [], [], []
    for pid, windows in data.items():
        for j, win in enumerate(windows[:window_num]):
            states = np.asarray(win["state"], dtype=float)
            actions = np.asarray(win["drug_dosage"], dtype=float)
            T = min(states.shape[0], len(actions))
            if T <= 0:
                continue
            w_ij = weight_map[(pid, j)]
            grid_idx = action_to_grid_index(actions[:T], grid_values).reshape(-1)
            for t in range(T):
                x = append_window_step_features(states[t], j, t, window_num, T)
                if baseline_kind == "grid_sowl":
                    row_weight = w_ij / float(T)
                elif baseline_kind == "grid_sal":
                    alpha_t = 1.0 / float(T)
                    row_weight = w_ij * alpha_t
                else:
                    raise ValueError("baseline_kind must be one of {'grid_sowl', 'grid_sal'}")
                X_rows.append(x)
                y_rows.append(int(grid_idx[t]))
                w_rows.append(float(row_weight))

    if not X_rows:
        raise ValueError("No training rows available for grid classifier baseline.")
    return (
        np.vstack(X_rows).astype(np.float32),
        np.asarray(y_rows, dtype=np.int64),
        np.asarray(w_rows, dtype=np.float32),
        weight_params,
    )


def _weighted_ce_for_shared_grid(model, X, y, weights):
    logits = model(X)
    ce = F.cross_entropy(logits, y, reduction="none")
    return torch.sum(weights * ce) / torch.clamp(weights.sum(), min=1e-8)


def _train_shared_grid_classifier(
    data,
    window_num,
    *,
    baseline_kind,
    grid_step=0.5,
    hidden=(32, 32),
    lr=1e-3,
    weight_decay=1e-4,
    epochs=200,
    batch_size=None,
    tau_R=1.0,
    device=None,
    patience=20,
    max_grad_norm=5.0,
    verbose=False,
):
    device = pick_device(device)
    grid_values = make_dose_grid(0.0, 5.0, grid_step)
    X_np, y_np, w_np, weight_params = _pack_shared_grid_classifier_rows(
        data,
        window_num,
        grid_values,
        baseline_kind=baseline_kind,
        tau_R=tau_R,
    )
    model = GridPolicyClassifier(
        in_dim=X_np.shape[1],
        n_actions=len(grid_values),
        hidden=hidden,
    ).to(device)
    X = torch.tensor(X_np, dtype=torch.float32, device=device)
    y = torch.tensor(y_np, dtype=torch.long, device=device)
    weights = torch.tensor(w_np, dtype=torch.float32, device=device)
    n = int(X.shape[0])
    if batch_size is None:
        batch_size = n
    batch_size = max(1, min(int(batch_size), n))

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = deepcopy(model.state_dict())
    best_loss = float("inf")
    bad_epochs = 0
    final_loss = float("nan")

    for epoch in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        batch_loss_sum = 0.0
        batch_count = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = _weighted_ce_for_shared_grid(model, X[idx], y[idx], weights[idx])
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            optimizer.step()
            batch_loss_sum += float(loss.detach().cpu())
            batch_count += 1

        model.eval()
        with torch.no_grad():
            train_loss = float(_weighted_ce_for_shared_grid(model, X, y, weights).detach().cpu())
        final_loss = train_loss
        if train_loss < best_loss - 1e-7:
            best_loss = train_loss
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % 25 == 0):
            mean_batch_loss = batch_loss_sum / max(1, batch_count)
            print(f"[{baseline_kind}] epoch={epoch} batch_loss={mean_batch_loss:.6f} train_ce={train_loss:.6f}")
        if patience is not None and bad_epochs >= int(patience):
            break

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "train_weighted_ce": float(best_loss if np.isfinite(best_loss) else final_loss),
        "weight_params": weight_params,
        "grid_step": float(grid_step),
    }
    if baseline_kind == "grid_sal":
        info["alpha_mode"] = "uniform"
    return model, grid_values, info


def train_grid_sowl_full_trajectory(
    data,
    window_num,
    grid_step=0.5,
    hidden=(32, 32),
    lr=1e-3,
    weight_decay=1e-4,
    epochs=200,
    batch_size=None,
    normalize_by_T=True,
    device=None,
    patience=20,
    max_grad_norm=5.0,
    verbose=False,
    tau_R=1.0,
):
    del normalize_by_T
    return _train_shared_grid_classifier(
        data,
        window_num,
        baseline_kind="grid_sowl",
        grid_step=grid_step,
        hidden=hidden,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_size=batch_size,
        tau_R=tau_R,
        device=device,
        patience=patience,
        max_grad_norm=max_grad_norm,
        verbose=verbose,
    )


def train_grid_sal(
    data,
    window_num,
    grid_step=0.5,
    hidden=(32, 32),
    lr=1e-3,
    weight_decay=1e-4,
    epochs=200,
    batch_size=None,
    device=None,
    patience=20,
    max_grad_norm=5.0,
    verbose=False,
    tau_R=1.0,
):
    return _train_shared_grid_classifier(
        data,
        window_num,
        baseline_kind="grid_sal",
        grid_step=grid_step,
        hidden=hidden,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_size=batch_size,
        tau_R=tau_R,
        device=device,
        patience=patience,
        max_grad_norm=max_grad_norm,
        verbose=verbose,
    )


@torch.no_grad()
def predict_grid_policy(data_eval, model, action_grid, window_num, device=None):
    """
    Return {pid: [array_of_predicted_actions_for_window_0, ...]}.
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
    model = model.to(device).eval()
    action_grid = np.asarray(action_grid, dtype=float)
    preds = {}
    for pid, windows in data_eval.items():
        preds[pid] = []
        for j, window in enumerate(windows[:window_num]):
            S = np.asarray(window["state"], dtype=float)
            T = int(S.shape[0])
            X_rows = [
                append_window_step_features(S[t], j, t, window_num, T)
                for t in range(T)
            ]
            if X_rows:
                X = torch.tensor(np.vstack(X_rows), dtype=torch.float32, device=device)
                logits = model(X)
                action_idx = torch.argmax(logits, dim=1).detach().cpu().numpy()
                pred_actions = grid_index_to_action(action_idx, action_grid).astype(float)
            else:
                pred_actions = np.asarray([], dtype=float)
            preds[pid].append(np.asarray(pred_actions, dtype=float))
    return preds


def prediction_dose_distribution(preds, decimals=4):
    values = []
    for pid, windows in preds.items():
        if str(pid).startswith("_"):
            continue
        for arr in windows:
            values.extend(np.asarray(arr, dtype=float).reshape(-1).tolist())
    if not values:
        return {}
    vals, counts = np.unique(np.round(np.asarray(values, dtype=float), decimals), return_counts=True)
    total = float(np.sum(counts))
    return {float(v): float(c / total) for v, c in zip(vals, counts)}


def make_broadcast_q_features(histories, actions):
    histories = np.asarray(histories, dtype=np.float32)
    if histories.ndim == 1:
        histories = histories.reshape(1, -1)
    actions = np.asarray(actions, dtype=np.float32).reshape(-1, 1)
    if histories.shape[0] != actions.shape[0]:
        raise ValueError("histories and actions must have the same number of rows.")
    return np.concatenate([histories, actions], axis=1)


def train_broadcast_q_regression(
    data,
    window_num,
    q_grid_step=0.25,
    gamma_q=0.0,
    lambda_support=0.05,
    regressor_type="gbrt",
    seed=0,
    verbose=False,
):
    """
    Broadcast-window Q-regression baseline using R_ij / T_ij as step reward.
    """
    del verbose
    H_rows, A_rows, y_rows = [], [], []
    for pid, windows in data.items():
        del pid
        for j, win in enumerate(windows[:window_num]):
            states = np.asarray(win["state"], dtype=float)
            actions = np.asarray(win["drug_dosage"], dtype=float)
            T = min(states.shape[0], len(actions))
            if T <= 0:
                continue
            y_step = float(win["value_diff"]) / float(T)
            for t in range(T):
                h = append_window_step_features(states[t], j, t, window_num, T)
                H_rows.append(h)
                A_rows.append(float(actions[t]))
                y_rows.append(y_step)

    if not H_rows:
        raise ValueError("No training rows available for Broadcast Q-reg.")

    H = np.vstack(H_rows).astype(np.float32)
    A = np.asarray(A_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=float)
    q_X = make_broadcast_q_features(H, A)

    regressor_type = str(regressor_type).lower()
    if regressor_type in {"gbrt", "gradientboosting", "gradient_boosting"}:
        q_model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            random_state=int(seed),
        )
        behavior_model = GradientBoostingRegressor(
            n_estimators=150,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            random_state=int(seed) + 7919,
        )
    elif regressor_type in {"rf", "randomforest", "random_forest"}:
        q_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            random_state=int(seed),
            n_jobs=-1,
        )
        behavior_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            random_state=int(seed) + 7919,
            n_jobs=-1,
        )
    else:
        raise ValueError("regressor_type must be one of {'gbrt', 'rf'}")

    behavior_model.fit(H, A)
    q_model.fit(q_X, y)
    q_pred = np.asarray(q_model.predict(q_X), dtype=float)
    info = {
        "q_grid_step": float(q_grid_step),
        "gamma_q": float(gamma_q),
        "lambda_support": float(lambda_support),
        "q_train_mse": float(np.mean((q_pred - y) ** 2)),
        "reward_assignment": "broadcast",
        "regressor_type": regressor_type,
    }
    return q_model, behavior_model, make_dose_grid(0.0, 5.0, q_grid_step), info


def predict_broadcast_q_regression(
    data_eval,
    q_model,
    behavior_model,
    window_num,
    q_grid_step=0.25,
    lambda_support=0.05,
    q_grid=None,
):
    if q_grid is None:
        q_grid = make_dose_grid(0.0, 5.0, q_grid_step)
    q_grid = np.asarray(q_grid, dtype=float)
    preds = {}
    boundary_hits = 0
    total = 0
    for pid, windows in data_eval.items():
        preds[pid] = []
        for j, win in enumerate(windows[:window_num]):
            states = np.asarray(win["state"], dtype=float)
            T = int(states.shape[0])
            pred_actions = []
            for t in range(T):
                h = append_window_step_features(states[t], j, t, window_num, T)
                m_beh = float(behavior_model.predict(h.reshape(1, -1))[0])
                H_rep = np.repeat(h.reshape(1, -1), len(q_grid), axis=0)
                q_vals = np.asarray(q_model.predict(make_broadcast_q_features(H_rep, q_grid)), dtype=float)
                scores = q_vals - float(lambda_support) * (q_grid - m_beh) ** 2
                idx = int(np.argmax(scores))
                pred_actions.append(float(q_grid[idx]))
                boundary_hits += int(idx == 0 or idx == len(q_grid) - 1)
                total += 1
            preds[pid].append(np.asarray(pred_actions, dtype=float))
    info = {
        "boundary_fraction": float(boundary_hits / total) if total else float("nan"),
        "pred_dose_distribution": prediction_dose_distribution(preds),
    }
    return preds, info


class AuxPhiNet(nn.Module):
    def __init__(self, state_dim, hidden=(64,64)):
        super().__init__()
        in_dim = state_dim + 1
        layers, last = [], in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
            last = h
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, S, A):
        if A.ndim == 1:
            A = A.unsqueeze(-1)
        SA = torch.cat([S, A], dim=1)
        return self.net(SA).squeeze(-1)

def collect_window_arrays(data, j):
    X_list, A_list, W_list = [], [], []
    for pid in data.keys():
        if j >= len(data[pid]): 
            continue
        X_ij = np.asarray(data[pid][j]["state"], dtype=float)        # (k,p)
        A_ij = np.asarray(data[pid][j]["drug_dosage"], dtype=float)  # (k,)
        R_ij = np.asarray(data[pid][j]["value_diff"])
        if R_ij.ndim == 0:
            W_ij = np.full(A_ij.shape[0], float(R_ij), dtype=float)
        elif R_ij.ndim == 1 and R_ij.shape[0] == A_ij.shape[0]:
            W_ij = R_ij.astype(float)
        else:
            W_ij = np.full(A_ij.shape[0], float(np.mean(R_ij)), dtype=float)
        X_list.append(X_ij); A_list.append(A_ij); W_list.append(W_ij)
    X = np.vstack(X_list).astype(np.float32, copy=False)
    A = np.concatenate(A_list, axis=0).astype(np.float32, copy=False)
    W = np.concatenate(W_list, axis=0).astype(np.float32, copy=False)
    return X, A, W


def pack_windows_for_dc(data, window_num, device, upper=5.0):
    caches = []
    rng = np.random.default_rng(1234)
    for j in range(window_num):
        try:
            X_np, A_np, W_np = collect_window_arrays(data, j)
        except ValueError:
            caches.append(None); 
            continue
        if X_np.size == 0:
            caches.append(None); 
            continue
        Xp_np = transition_many(X_np, A_np, upper=upper, rng=rng)  # [-1,1]
        X_t  = torch.tensor(X_np, dtype=torch.float32, device=device)
        A_t  = torch.tensor(A_np, dtype=torch.float32, device=device)
        W_t  = torch.tensor(W_np, dtype=torch.float32, device=device)
        Xp_t = torch.tensor(Xp_np, dtype=torch.float32, device=device)
        caches.append((X_t, A_t, W_t, Xp_t))
    return caches

def build_aux_td_tuples(data,reward_choose="aux"):
    S_list, A_list, Sp_list, R_list, J_list = [], [], [], [], []
    for pid in data.keys():
        for j in range(len(data[pid])):
            S = np.asarray(data[pid][j]["state"],   dtype=float)    # [k,d]
            A = np.asarray(data[pid][j]["drug_dosage"], dtype=float)  # [k]
            if reward_choose=="aux":
                r = np.asarray(data[pid][j]["reward2"], dtype=float)    # [k]
            elif reward_choose in {"win", "reward"}:
                r = np.asarray(data[pid][j]["reward"], dtype=float)
            else:
                raise ValueError("reward_choose must be one of {'aux', 'win', 'reward'}")
            k = len(A)
            Sp = np.vstack([S[1:], S[-1:]])                         # [k,d]

            S_list.append(S);  A_list.append(A)
            Sp_list.append(Sp); R_list.append(r)
            J_list.append(np.full(k, j, dtype=np.int64))

    S_all  = np.vstack(S_list).astype(np.float32)
    A_all  = np.concatenate(A_list).astype(np.float32)
    Sp_all = np.vstack(Sp_list).astype(np.float32)
    Raux   = np.concatenate(R_list).astype(np.float32)
    J_all  = np.concatenate(J_list).astype(np.int64)
    return S_all, A_all, Sp_all, Raux, J_all
def pack_aux_rewards_for_dc(data, window_num, device, reward_choose="aux"):
    caches = []
    for j in range(window_num):
        X_list, A_list, R2_list = [], [], []
        for pid in data.keys():
            if j >= len(data[pid]): 
                continue
            S  = np.asarray(data[pid][j]["state"],      dtype=float)   # [k,d]
            A  = np.asarray(data[pid][j]["drug_dosage"],dtype=float)   # [k]
            if reward_choose == "aux":
                r2 = np.asarray(data[pid][j]["reward2"], dtype=float)
            elif reward_choose in {"win", "reward"}:
                r2 = np.asarray(data[pid][j]["reward"], dtype=float)
            else:
                raise ValueError("reward_choose must be one of {'aux', 'win', 'reward'}")
            X_list.append(S); A_list.append(A); R2_list.append(r2)
        if not X_list:
            caches.append(None); 
            continue
        X_np  = np.vstack(X_list).astype(np.float32)
        A_np  = np.concatenate(A_list).astype(np.float32)
        R2_np = np.concatenate(R2_list).astype(np.float32)
        X_t   = torch.tensor(X_np,  dtype=torch.float32, device=device)
        A_t   = torch.tensor(A_np,  dtype=torch.float32, device=device)
        R2_t  = torch.tensor(R2_np, dtype=torch.float32, device=device)
        caches.append((X_t, A_t, R2_t))
    return caches


            


def max_phi_over_actions_grid(phi_net, Xp, upper=5.0, grid_K=41, chunk_size=8192):
    device = Xp.device
    Agrid = torch.linspace(0.0, float(upper), steps=grid_K, device=device)  # [G]
    N = Xp.shape[0]
    out = []
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        xb = Xp[start:end]                     # [B, d]
        B = xb.size(0)
        Xrep = xb.repeat_interleave(Agrid.numel(), dim=0)         # [B*G, d]
        Arep = Agrid.repeat(B)                                     # [B*G]
        vals = phi_net(Xrep, Arep).view(B, -1)                     # [B, G]
        out.append(vals.max(dim=1).values)                         # [B]
    return torch.cat(out, dim=0)                                   # [N]

# in use (combined DC: main_dc + lambda_dc_aux * aux_dc [+ lambda_distill * distill])
def train_dc_with_aux_fast(
    data, window_num=3,
    phi_n=0.01,
    hidden=(64,64), dmax=5.0, link='sigmoid',
    gamma_aux=0.9, alpha_shape=0.1,
    lambda_phi=1.0,
    lambda_distill=0.0,
    teacher_dict=None,
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=True, upper=5.0,
    max_grad_norm=None, print_every=10,
    lambda_dc_aux=1.0,
    k_phi=1,
    k_pi=1,
    patience_dc=15,
    patience_phi=15,
    min_delta=1e-8  ,
    maxq_grid=41, maxq_chunk=8192,
    reward_choose="aux",
    policy_init=None,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
):
    device = pick_device(device)

    train_data, val_data = split_train_validation_data(
        data, val_ratio=train_val_ratio, split_seed=train_val_seed
    )
    has_val = bool(val_data)

    first_key = next(iter(data.keys()))
    state_dim = len(data[first_key][0]["state"][0])
    policy = WindowedDoseNet(window_num, state_dim, hidden=hidden, dmax=dmax, link=link).to(device)
    if policy_init is not None:
        policy.load_state_dict(policy_init, strict=False)
    phi_net = AuxPhiNet(state_dim, hidden=hidden).to(device)

    opt_phi = optim.Adam(phi_net.parameters(), lr=lr, weight_decay=weight_decay)
    opt_pi  = optim.Adam(policy.parameters(),  lr=lr, weight_decay=weight_decay)
    huber = nn.SmoothL1Loss(reduction='mean')

    S_all, A_all, Sp_all, Raux_all, J_all = build_aux_td_tuples(
        train_data, reward_choose=reward_choose
    )
    S_t  = torch.tensor(S_all,   dtype=torch.float32, device=device)
    A_t  = torch.tensor(A_all,   dtype=torch.float32, device=device)
    Sp_t = torch.tensor(Sp_all,  dtype=torch.float32, device=device)
    R_t  = torch.tensor(Raux_all,dtype=torch.float32, device=device)
    J_t  = torch.tensor(J_all,   dtype=torch.long,    device=device)

    has_val = bool(val_data)
    if has_val:
        S_all_v, A_all_v, Sp_all_v, Raux_all_v, J_all_v = build_aux_td_tuples(
            val_data, reward_choose=reward_choose
        )
        S_tv  = torch.tensor(S_all_v,   dtype=torch.float32, device=device)
        A_tv  = torch.tensor(A_all_v,   dtype=torch.float32, device=device)
        Sp_tv = torch.tensor(Sp_all_v,  dtype=torch.float32, device=device)
        R_tv  = torch.tensor(Raux_all_v,dtype=torch.float32, device=device)
        J_tv  = torch.tensor(J_all_v,   dtype=torch.long,    device=device)
    else:
        S_tv, A_tv, Sp_tv, R_tv, J_tv = S_t, A_t, Sp_t, R_t, J_t

    caches = pack_windows_for_dc(train_data, window_num, device=device, upper=upper)
    caches_val = (
        pack_windows_for_dc(val_data, window_num, device=device, upper=upper)
        if has_val else caches
    )

    aux_dc_caches = pack_aux_rewards_for_dc(train_data, window_num, device=device)
    aux_dc_caches_val = (
        pack_aux_rewards_for_dc(val_data, window_num, device=device)
        if has_val else aux_dc_caches
    )

    distill_cache = {}
    if (teacher_dict is not None) and (lambda_distill > 0):
        for j in range(window_num):
            if caches[j] is None: 
                continue
            Xj_t = caches[j][0]
            Xj   = Xj_t.detach().cpu().numpy()
            if isinstance(teacher_dict.get(j), tuple):
                svr, _ = teacher_dict[j]
                muj = svr.predict(Xj).astype(np.float32)
            else:
                muj = np.asarray(teacher_dict[j], dtype=np.float32)
                if muj.shape[0] != Xj.shape[0]:
                    raise ValueError(f"teacher for window {j} length mismatch.")
            distill_cache[j] = (Xj_t, torch.tensor(muj, dtype=torch.float32, device=device))

    @torch.no_grad()
    def eval_losses():
        tot, denom = torch.tensor(0.0, device=device), 0
        for j, pack in enumerate(caches_val):
            if pack is None: continue
            X, A_obs, W, Xp = pack
            mu      = policy(j, X)
            mu_next = policy(j, Xp)
            resid = (A_obs - mu).abs()
            Qw    = _sigmoid_indicator(resid, phi_n)
            phi_s      = phi_net(X, A_obs)                                             # [N]
            phi_sp_max = max_phi_over_actions_grid(phi_net, Xp, upper, maxq_grid, maxq_chunk)  # [N]

            shape = alpha_shape * (gamma_aux * phi_sp_max - phi_s)
            w     = torch.clamp(W - shape, min=0.0)
            tot  += (w * Qw * resid).sum()
            denom += w.shape[0]
        loss_main = tot / max(1.0, denom)

        # aux TD
        a_next = torch.empty_like(A_tv)
        for j in range(window_num):
            mask = (J_tv == j)
            if mask.any():
                a_next[mask] = policy(j, Sp_tv[mask])
        phi_sa   = phi_net(S_tv,  A_tv)
        phi_spap = phi_net(Sp_tv, a_next)
        td_target = R_tv + gamma_aux * phi_spap
        loss_phi  = huber(phi_sa, td_target)

        # aux-DC
        tot_auxdc, denom_auxdc = torch.tensor(0.0, device=device), 0
        for j, pack in enumerate(aux_dc_caches_val):
            if pack is None: continue
            X_r2, A_r2, R2 = pack
            mu_r2  = policy(j, X_r2)
            resid  = (A_r2 - mu_r2).abs()
            Q_r2   = _sigmoid_indicator(resid, phi_n)
            tot_auxdc += (R2 * Q_r2 * resid).sum()
            denom_auxdc += R2.shape[0]
        loss_auxdc = tot_auxdc / max(1.0, denom_auxdc)

        loss_dist = torch.tensor(0.0, device=device)
        if distill_cache and lambda_distill != 0.0:
            chunk = []
            for j, (Xj_t, muj_t) in distill_cache.items():
                pred = policy(j, Xj_t)
                chunk.append(((pred - muj_t) ** 2).mean())
            loss_dist = torch.stack(chunk).mean()

        loss_dc_comb = loss_main + lambda_dc_aux * loss_auxdc + lambda_distill * loss_dist
        return loss_main, loss_phi, loss_auxdc, loss_dist, loss_dc_comb

    best_dc, wait_dc = float('inf'), 0
    best_phi, wait_phi = float('inf'), 0
    active_dc, active_phi = True, True

    for ep in range(1, epochs + 1):
        if active_phi:
            for _ in range(max(1, k_phi)):
                opt_phi.zero_grad(set_to_none=True)
                with torch.no_grad():
                    a_next = torch.empty_like(A_t)
                    for j in range(window_num):
                        mask = (J_t == j)
                        if mask.any():
                            a_next[mask] = policy(j, Sp_t[mask])
                phi_sa   = phi_net(S_t,  A_t)
                phi_spap = phi_net(Sp_t, a_next)
                td_target = R_t + gamma_aux * phi_spap
                loss_phi_step = lambda_phi * huber(phi_sa, td_target)
                loss_phi_step.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(phi_net.parameters(), max_grad_norm)
                opt_phi.step()

        if active_dc:
            for _ in range(max(1, k_pi)):
                opt_pi.zero_grad(set_to_none=True)

                tot, denom = torch.tensor(0.0, device=device), 0
                for j, pack in enumerate(caches):
                    if pack is None: 
                        continue
                    X, A_obs, W, Xp = pack
                    mu = policy(j, X)
                    resid = (A_obs - mu).abs()
                    Qw    = _sigmoid_indicator(resid, phi_n)
                    with torch.no_grad():
                        mu_next = policy(j, Xp)
                        phi_s  = phi_net(X,  mu)
                        phi_sp = phi_net(Xp, mu_next)
                        shape  = alpha_shape * (gamma_aux * phi_sp - phi_s)
                        w      = torch.clamp(W - shape,min=0)
                    tot   += (w * Qw * resid).sum()

                    denom += w.shape[0]
                loss_main_step = tot / max(1, denom)

                # aux-DC
                tot_auxdc, denom_auxdc = torch.tensor(0.0, device=device), 0
                for j, pack in enumerate(aux_dc_caches):
                    if pack is None: continue
                    X_r2, A_r2, R2 = pack
                    mu_r2  = policy(j, X_r2)
                    resid  = (A_r2 - mu_r2).abs()
                    Q_r2   = _sigmoid_indicator(resid, phi_n)
                    tot_auxdc += (R2 * Q_r2 * resid).sum()
                    denom_auxdc += R2.shape[0]
                loss_auxdc_step = tot_auxdc / max(1, denom_auxdc)

                loss_dist_step = torch.tensor(0.0, device=device)
                if distill_cache and lambda_distill != 0.0:
                    chunk = []
                    for j, (Xj_t, muj_t) in distill_cache.items():
                        pred = policy(j, Xj_t)
                        chunk.append(((pred - muj_t) ** 2).mean())
                    loss_dist_step = torch.stack(chunk).mean()

                loss_pi = loss_main_step + lambda_dc_aux * loss_auxdc_step + lambda_distill * loss_dist_step
                loss_pi.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                opt_pi.step()

        l_main, l_phi, l_auxdc, l_dist, l_dc_comb = eval_losses()

        if active_dc:
            if l_dc_comb < best_dc - min_delta:
                best_dc = float(l_dc_comb); wait_dc = 0
            else:
                wait_dc += 1
                if wait_dc >= patience_dc:
                    active_dc = False
                    if verbose: print("[early-stop] freeze DC (main+auxdc[+dist])")

        if active_phi:
            if l_phi < best_phi - min_delta:
                best_phi = float(l_phi); wait_phi = 0
            else:
                wait_phi += 1
                if wait_phi >= patience_phi:
                    active_phi = False
                    if verbose: print("[early-stop] freeze PHI (TD)")

        if verbose and (ep == 1 or ep == epochs or (ep % print_every == 0)):
            tags = []
            if not active_dc:  tags.append("DC-FROZEN")
            if not active_phi: tags.append("PHI-FROZEN")
            tagstr = (" [" + ",".join(tags) + "]") if tags else ""
            print(f"[ep {ep:03d}/{epochs}] "
                  f"main={float(l_main):.6f} | auxDC={float(l_auxdc):.6f} | "
                  f"aux(TD)={float(l_phi):.6f} | dist={float(l_dist):.6f} | "
                  f"dc_comb={float(l_dc_comb):.6f}{tagstr}")

        if (not active_dc) and (not active_phi):
            if verbose: print("Both objectives early-stopped. Training finished.")
            break

    return policy, phi_net

#----- step-reward model: r_j(s,a) -----
class RewardNet(nn.Module):
    def __init__(self, window_num, state_dim, hidden=(64,64)):
        super().__init__()
        self.nets = nn.ModuleList()
        for _ in range(window_num):
            layers, last = [], state_dim + 1
            for h in hidden:
                layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
                last = h
            layers += [nn.Linear(last, 1)]
            self.nets.append(nn.Sequential(*layers))

    def forward(self, j, S, A):
        if A.ndim == 1: A = A.unsqueeze(-1)
        return self.nets[j](torch.cat([S, A], dim=1)).squeeze(-1)  # [N]


def pack_reward_supervision(data, j, device):
    Xs, As, ep_ids, Rw_list = [], [], [], []
    ep = 0
    for pid in data.keys():
        if j >= len(data[pid]): continue
        S  = np.asarray(data[pid][j]["state"],       dtype=float)
        A  = np.asarray(data[pid][j]["drug_dosage"], dtype=float)
        Rw = float(np.asarray(data[pid][j]["value_diff"]))
        n  = len(A)
        Xs.append(S);  As.append(A)
        ep_ids.append(np.full(n, ep, dtype=np.int64))
        Rw_list.append(Rw); ep += 1
    if not Xs: 
        return None
    S_all   = torch.tensor(np.vstack(Xs),          dtype=torch.float32, device=device)
    A_all   = torch.tensor(np.concatenate(As),     dtype=torch.float32, device=device)
    ep_ids  = torch.tensor(np.concatenate(ep_ids), dtype=torch.long,    device=device)
    R_win   = torch.tensor(Rw_list,                dtype=torch.float32, device=device)
    return S_all, A_all, ep_ids, R_win


def build_main_td_from_reward_model(data, reward_net, window_num, device):
    S_list, A_list, Sp_list, R_list, Done_list = [], [], [], [], []
    for pid in data.keys():
        for j in range(len(data[pid])):
            S  = torch.tensor(np.asarray(data[pid][j]["state"],       dtype=float),
                              dtype=torch.float32, device=device)            # [k,d]
            A  = torch.tensor(np.asarray(data[pid][j]["drug_dosage"], dtype=float),
                              dtype=torch.float32, device=device)            # [k]
            k  = A.numel()
            Sp = torch.vstack([S[1:], S[-1:]])                                # [k,d]
            with torch.no_grad():
                r_hat = reward_net(j, S, A)                                   # [k]
            done = torch.zeros(k, dtype=torch.bool, device=device); done[-1] = True

            S_list.append(S); A_list.append(A); Sp_list.append(Sp)
            R_list.append(r_hat); Done_list.append(done)

    S_all  = torch.cat(S_list,  dim=0)
    A_all  = torch.cat(A_list,  dim=0)
    Sp_all = torch.cat(Sp_list, dim=0)
    R_all  = torch.cat(R_list,  dim=0)
    D_all  = torch.cat(Done_list, dim=0)   # bool
    return S_all, A_all, Sp_all, R_all, D_all

def train_reward_model(
    data,
    window_num,
    state_dim,
    device,
    hidden=(8, 8),
    lr=1e-3,
    weight_decay=1e-4,
    epochs=200,
    print_every=20,
    patience=15,
    min_delta=1e-6,
    verbose=False,
    validation_ratio: float = 0.0,
    validation_seed: int | None = None,
):
    rnet = RewardNet(window_num, state_dim, hidden=hidden).to(device)
    opt  = optim.Adam(rnet.parameters(), lr=lr, weight_decay=weight_decay)
    best, wait = float('inf'), 0
    huber = nn.SmoothL1Loss(reduction='mean')

    train_data, val_data = split_train_validation_data(
        data, val_ratio=validation_ratio, split_seed=validation_seed
    )
    has_val = bool(val_data)

    for ep in range(1, epochs+1):
        opt.zero_grad(set_to_none=True)
        total, denom = torch.tensor(0.0, device=device), 0
        for j in range(window_num):
            pack = pack_reward_supervision(train_data, j, device)
            if pack is None: continue
            Sj, Aj, ep_ids, Rw = pack                       # Sj:[N,d], Aj:[N], ep_ids:[N], Rw:[E]
            pred_step = rnet(j, Sj, Aj)                     # [N]
            # segment-sum: sum_{t∈episode e} r_hat_t
            sum_pred = torch.zeros(Rw.shape[0], dtype=torch.float32, device=device)
            sum_pred.index_add_(0, ep_ids, pred_step)
            loss_j = huber(sum_pred, Rw)
            total += loss_j; denom += 1
        if denom == 0: break
        loss = total / denom
        loss.backward(); opt.step()

        if verbose and ((ep == 1) or (ep % print_every == 0)):
            print(f"[RewardNet ep {ep:03d}] agg-loss={float(loss):.6f}")

        if has_val:
            with torch.no_grad():
                val_total, val_denom = torch.tensor(0.0, device=device), 0
                for j in range(window_num):
                    pack_v = pack_reward_supervision(val_data, j, device)
                    if pack_v is None:
                        continue
                    Sv, Av, ep_ids_v, Rw_v = pack_v
                    pred_v = rnet(j, Sv, Av)
                    sum_pred_v = torch.zeros(Rw_v.shape[0], dtype=torch.float32, device=device)
                    sum_pred_v.index_add_(0, ep_ids_v, pred_v)
                    val_total += huber(sum_pred_v, Rw_v)
                    val_denom += 1
            if val_denom == 0:
                cur = float(loss.detach().cpu())
            else:
                cur = float((val_total / val_denom).detach().cpu())
        else:
            cur = float(loss.detach().cpu())

        if cur < best - min_delta:
            best, wait = cur, 0
            best_state = deepcopy(rnet.state_dict())
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print("RewardNet early-stopped.")
                break

    if 'best_state' in locals():
        rnet.load_state_dict(best_state)
    return rnet


def q_pos(q, eps=1e-6):
    return F.softplus(q) + eps


# ---------------- common: max over actions (grid) ----------------
def max_over_actions_grid(q_net, X, upper=5.0, grid_K=41, chunk_size=8192):
    device = X.device
    Agrid = torch.linspace(0.0, float(upper), steps=grid_K, device=device)  # [G]
    N = X.shape[0]; outs = []
    for st in range(0, N, chunk_size):
        ed = min(st + chunk_size, N)
        xb = X[st:ed]                     # [B,d]
        B  = xb.size(0)
        Xrep = xb.repeat_interleave(Agrid.numel(), dim=0)  # [B*G,d]
        Arep = Agrid.repeat(B)                              # [B*G]
        vals = q_net(Xrep, Arep).view(B, -1)                # [B,G]
        outs.append(vals.max(dim=1).values)                 # [B]
    return torch.cat(outs, dim=0)                           # [N]


def max_over_actions_grid_window(r_net, j, X, upper=5.0, grid_K=41, chunk_size=8192):
    device = X.device
    Agrid = torch.linspace(0.0, float(upper), steps=grid_K, device=device)   # [G]
    N = X.shape[0]; outs = []
    for st in range(0, N, chunk_size):
        ed = min(st + chunk_size, N)
        xb = X[st:ed]                                  # [B,d]
        B  = xb.size(0)
        Xrep = xb.repeat_interleave(Agrid.numel(), 0)  # [B*G,d]
        Arep = Agrid.repeat(B)                         # [B*G]
        vals = r_net(j, Xrep, Arep).view(B, -1)        # <<< CHANGED: pass j
        outs.append(vals.max(dim=1).values)            # [B]
    return torch.cat(outs, dim=0)    


def build_main_td_tuples_terminal(data):
    S_list, A_list, Sp_list, R_list, J_list = [], [], [], [], []
    for pid in data.keys():
        for j in range(len(data[pid])):
            S  = np.asarray(data[pid][j]["state"],       dtype=float)      # (k,d)
            A  = np.asarray(data[pid][j]["drug_dosage"], dtype=float)      # (k,)
            Rw = float(np.asarray(data[pid][j]["value_diff"]))
            k  = len(A)
            Sp = np.vstack([S[1:], S[-1:]])                                # (k,d)
            r  = np.zeros(k, dtype=np.float32); r[-1] = Rw

            S_list.append(S);  A_list.append(A);  Sp_list.append(Sp); R_list.append(r)
            J_list.append(np.full(k, j, dtype=np.int64))

    S_all  = np.vstack(S_list).astype(np.float32)
    A_all  = np.concatenate(A_list).astype(np.float32)
    Sp_all = np.vstack(Sp_list).astype(np.float32)
    R_all  = np.concatenate(R_list).astype(np.float32)
    J_all  = np.concatenate(J_list).astype(np.int64)
    return S_all, A_all, Sp_all, R_all, J_all

def pack_aux_rewards_for_dc_with_next(data, window_num, device):
    caches = []
    for j in range(window_num):
        Xs, As, Rs, Sps = [], [], [], []
        for pid in data.keys():
            if j >= len(data[pid]): continue
            S  = np.asarray(data[pid][j]["state"],   dtype=float)      # (k,d)
            A  = np.asarray(data[pid][j]["drug_dosage"], dtype=float)  # (k,)
            R2 = np.asarray(data[pid][j]["reward2"], dtype=float)      # (k,)
            Sp = np.vstack([S[1:], S[-1:]])
            Xs.append(S);  As.append(A);  Rs.append(R2);  Sps.append(Sp)
        if not Xs:
            caches.append(None); continue
        X  = torch.tensor(np.vstack(Xs),  dtype=torch.float32, device=device)
        A  = torch.tensor(np.concatenate(As), dtype=torch.float32, device=device)
        R2 = torch.tensor(np.concatenate(Rs), dtype=torch.float32, device=device)
        Sp = torch.tensor(np.vstack(Sps), dtype=torch.float32, device=device)
        caches.append((X, A, R2, Sp))
    return caches

def pack_aux_rewards_for_dc_with_next_patient_loss(data, window_num, device):
    """Pack aux rewards, next states, and patient-level step weights."""
    caches = []
    n_patients = max(1, len(data))
    total_steps = _patient_total_steps(data, window_num)
    for j in range(window_num):
        Xs, As, Rs, Sps, Ws = [], [], [], [], []
        for pid in data.keys():
            if j >= len(data[pid]):
                continue
            S = np.asarray(data[pid][j]["state"], dtype=float)
            A = np.asarray(data[pid][j]["drug_dosage"], dtype=float)
            R2 = np.asarray(data[pid][j]["reward2"], dtype=float)
            n_ij = int(len(A))
            if n_ij == 0:
                continue
            Sp = np.vstack([S[1:], S[-1:]])
            Xs.append(S)
            As.append(A)
            Rs.append(R2)
            Sps.append(Sp)
            Ws.append(np.full(n_ij, 1.0 / (n_patients * total_steps[pid]), dtype=np.float32))
        if not Xs:
            caches.append(None)
            continue
        X = torch.tensor(np.vstack(Xs), dtype=torch.float32, device=device)
        A = torch.tensor(np.concatenate(As), dtype=torch.float32, device=device)
        R2 = torch.tensor(np.concatenate(Rs), dtype=torch.float32, device=device)
        Sp = torch.tensor(np.vstack(Sps), dtype=torch.float32, device=device)
        W = torch.tensor(np.concatenate(Ws), dtype=torch.float32, device=device)
        caches.append((X, A, R2, Sp, W))
    return caches


class QwNet(nn.Module):
    def __init__(self, state_dim, hidden=(16,16)):
        super().__init__()
        in_dim = state_dim + 1
        layers, last = [], in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
            last = h
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, S, A):
        if A.ndim == 1: A = A.unsqueeze(-1)
        return self.net(torch.cat([S, A], dim=1)).squeeze(-1)


def train_dc_with_aux_fast2(
    data, window_num=3,
    phi_n=0.01,
    hidden=(64,64), dmax=5.0, link='sigmoid',
    gamma_aux=0.9,
    gamma_main=0.9,
    alpha_shape=0.1,
    alpha_aux_shape=1.0,
    lambda_phi=1.0,
    lambda_distill=0.0,
    teacher_dict=None,
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=True, upper=5.0,
    max_grad_norm=None, print_every=10,
    lambda_dc_aux=1.0,
    k_q=1, k_phi=1, k_pi=1,
    patience_dc=15, patience_phi=15, patience_q=10, min_delta=1e-8,
    maxq_grid=41, maxq_chunk=8192, policy_init=None,
    train_phi=True,
    use_main_dc=False,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
):
    device = pick_device(device)

    # ----- models -----
    first_key = next(iter(data.keys()))
    state_dim = len(data[first_key][0]["state"][0])
    policy = WindowedDoseNet(window_num, state_dim, hidden=hidden, dmax=dmax, link=link).to(device)
    if policy_init is not None:
        policy.load_state_dict(policy_init, strict=False)
    phi_net = AuxPhiNet(state_dim, hidden=hidden).to(device)
    qw_net  = QwNet(state_dim, hidden=hidden).to(device)       # Q_w(s,a)

    opt_phi = optim.Adam(phi_net.parameters(), lr=lr, weight_decay=weight_decay)
    opt_q   = optim.Adam(qw_net.parameters(),  lr=lr, weight_decay=weight_decay)
    opt_pi  = optim.Adam(policy.parameters(),  lr=lr, weight_decay=weight_decay)
    huber = nn.SmoothL1Loss(reduction='mean')
    alpha_shape_eff = alpha_shape if train_phi else 0.0

    train_data, val_data = split_train_validation_data(
        data, val_ratio=train_val_ratio, split_seed=train_val_seed
    )

    # ----- TD tuples -----
    S_aux, A_aux, Sp_aux, R_aux, J_aux = build_aux_td_tuples(train_data)
    S_aux = torch.tensor(S_aux,  dtype=torch.float32, device=device)
    A_aux = torch.tensor(A_aux,  dtype=torch.float32, device=device)
    Sp_aux= torch.tensor(Sp_aux, dtype=torch.float32, device=device)
    R_aux = torch.tensor(R_aux,  dtype=torch.float32, device=device)
    J_aux = torch.tensor(J_aux,  dtype=torch.long,    device=device)

    S_w, A_w, Sp_w, R_w, J_w = build_main_td_tuples_terminal(train_data)
    S_w  = torch.tensor(S_w,   dtype=torch.float32, device=device)
    A_w  = torch.tensor(A_w,   dtype=torch.float32, device=device)
    Sp_w = torch.tensor(Sp_w,  dtype=torch.float32, device=device)
    R_w  = torch.tensor(R_w,   dtype=torch.float32, device=device)
    J_w  = torch.tensor(J_w,   dtype=torch.long,    device=device)
    has_val = bool(val_data)
    if has_val:
        S_aux_v, A_aux_v, Sp_aux_v, R_aux_v, J_aux_v = build_aux_td_tuples(val_data)
        S_w_v, A_w_v, Sp_w_v, R_w_v, J_w_v = build_main_td_tuples_terminal(val_data)
        S_w_val  = torch.tensor(S_w_v,   dtype=torch.float32, device=device)
        A_w_val  = torch.tensor(A_w_v,   dtype=torch.float32, device=device)
        Sp_w_val = torch.tensor(Sp_w_v,  dtype=torch.float32, device=device)
        R_w_val  = torch.tensor(R_w_v,   dtype=torch.float32, device=device)
        J_w_val  = torch.tensor(J_w_v,   dtype=torch.long,    device=device)
        S_aux_val = torch.tensor(S_aux_v,  dtype=torch.float32, device=device)
        A_aux_val = torch.tensor(A_aux_v,  dtype=torch.float32, device=device)
        Sp_aux_val = torch.tensor(Sp_aux_v, dtype=torch.float32, device=device)
        R_aux_val = torch.tensor(R_aux_v, dtype=torch.float32, device=device)
        J_aux_val = torch.tensor(J_aux_v, dtype=torch.long,    device=device)
    else:
        S_w_val, A_w_val, Sp_w_val, R_w_val, J_w_val = S_w, A_w, Sp_w, R_w, J_w
        S_aux_val, A_aux_val, Sp_aux_val, R_aux_val, J_aux_val = S_aux, A_aux, Sp_aux, R_aux, J_aux

    reward_net = train_reward_model(
        train_data, window_num, state_dim, device,
        hidden=hidden, lr=lr, weight_decay=weight_decay,
        epochs=400, print_every=20, patience=10,
        validation_ratio=train_val_ratio,
        validation_seed=train_val_seed,
    )
    S_w, A_w, Sp_w, Rhat_w, Done_w = build_main_td_from_reward_model(
        train_data, reward_net, window_num, device
    )
    if has_val:
        S_w_val, A_w_val, Sp_w_val, Rhat_w_val, Done_w_val = build_main_td_from_reward_model(
            val_data, reward_net, window_num, device
        )
    else:
        S_w_val, A_w_val, Sp_w_val, Rhat_w_val, Done_w_val = S_w, A_w, Sp_w, Rhat_w, Done_w

    caches_main = pack_windows_for_dc(train_data, window_num, device=device, upper=upper)
    caches_main_val = (
        pack_windows_for_dc(val_data, window_num, device=device, upper=upper)
        if has_val else caches_main
    )
    caches_aux  = pack_aux_rewards_for_dc_with_next(train_data, window_num, device=device)
    caches_aux_val = (
        pack_aux_rewards_for_dc_with_next(val_data, window_num, device=device)
        if has_val else caches_aux
    )

    distill_cache = {}
    if (teacher_dict is not None) and (lambda_distill > 0):
        for j in range(window_num):
            pack = caches_main[j]
            if pack is None: continue
            Xj_t = pack[0]
            Xj = Xj_t.detach().cpu().numpy()
            if isinstance(teacher_dict.get(j), tuple):
                svr, _ = teacher_dict[j]
                muj = svr.predict(Xj).astype(np.float32)
            else:
                muj = np.asarray(teacher_dict[j], dtype=np.float32)
            distill_cache[j] = (Xj_t, torch.tensor(muj, dtype=torch.float32, device=device))

    @torch.no_grad()
    def eval_losses():
        tot, denom = torch.tensor(0.0, device=device), 0
        if use_main_dc:
            for j, pack in enumerate(caches_main_val):
                if pack is None: continue
                X, A_obs, W, Xp = pack
                mu = policy(j, X)
                resid = (A_obs - mu).abs()
                Qw = _sigmoid_indicator(resid, phi_n)
                if train_phi and alpha_shape_eff != 0.0:
                    phi_s      = phi_net(X, A_obs)
                    phi_sp_max = max_over_actions_grid(phi_net, Xp, upper, maxq_grid, maxq_chunk)
                    w = torch.clamp(W - alpha_shape_eff * (gamma_aux * phi_sp_max - phi_s), min=0.0)
                else:
                    w = torch.clamp(W, min=0.0)
                tot += (w * Qw * resid).sum(); denom += w.shape[0]
        loss_main = tot / max(1, denom) if use_main_dc else torch.tensor(0.0, device=device)
        if train_phi:
            a_next = torch.empty_like(A_aux)
            for j in range(window_num):
                mask = (J_aux == j)
                if mask.any():
                    a_next[mask] = policy(j, Sp_aux[mask])
            a_next = torch.empty_like(A_aux_val)
            for j in range(window_num):
                mask = (J_aux_val == j)
                if mask.any():
                    a_next[mask] = policy(j, Sp_aux_val[mask])
            td_phi = R_aux_val + gamma_aux * phi_net(Sp_aux_val, a_next)
            loss_phi = huber(phi_net(S_aux_val, A_aux_val), td_phi)
        else:
            loss_phi = torch.tensor(0.0, device=device)

        tot_aux, denom_aux = torch.tensor(0.0, device=device), 0
        for j, pack in enumerate(caches_aux_val):
            if pack is None: continue
            X, A, R2, Sp = pack
            mu = policy(j, X)
            resid = (A - mu).abs()
            Qwmask = _sigmoid_indicator(resid, phi_n)
            with torch.no_grad():
                q_sa     = reward_net(j, X, A)                                                       # <<< CHANGED
                q_sp_max = max_over_actions_grid_window(reward_net, j, Sp, upper, maxq_grid, maxq_chunk)  # <<< CHANGED
                r2_tilde = R2 - alpha_aux_shape * (gamma_main * q_pos(q_sp_max) - q_pos(q_sa))
                
            tot_aux  += (r2_tilde * Qwmask * resid).sum()
            denom_aux += R2.shape[0]
        loss_auxdc = tot_aux / max(1, denom_aux)

        # distill
        loss_dist = torch.tensor(0.0, device=device)
        if distill_cache and lambda_distill != 0.0:
            chunk = []
            for j,(Xj_t, muj_t) in distill_cache.items():
                pred = policy(j, Xj_t)
                chunk.append(((pred - muj_t) ** 2).mean())
            loss_dist = torch.stack(chunk).mean()

        loss_dc_comb = loss_main + lambda_dc_aux * loss_auxdc + lambda_distill * loss_dist
        return loss_main, loss_phi, loss_auxdc, loss_dist, loss_dc_comb

    best_dc, wait_dc   = float('inf'), 0
    best_phi, wait_phi = float('inf'), 0
    best_q, wait_q     = float('inf'), 0
    active_dc, active_phi, active_q = True, bool(train_phi), True

    for ep in range(1, epochs+1):

        if active_q:
            for _ in range(max(1, k_q)):
                opt_q.zero_grad(set_to_none=True)
                q_sa = qw_net(S_w, A_w)
                with torch.no_grad():
                    q_spmax = max_over_actions_grid(qw_net, Sp_w, upper, maxq_grid, maxq_chunk)
                    q_spmax = q_spmax * (~Done_w)
                td_q  = Rhat_w + gamma_main * q_spmax
                loss_q = huber(q_sa, td_q)
                loss_q.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(qw_net.parameters(), max_grad_norm)
                opt_q.step()


        if active_phi:
            for _ in range(max(1, k_phi)):
                opt_phi.zero_grad(set_to_none=True)
                with torch.no_grad():
                    a_next = torch.empty_like(A_aux)
                    for j in range(window_num):
                        mask = (J_aux == j)
                        if mask.any():
                            a_next[mask] = policy(j, Sp_aux[mask])
                td_phi = R_aux + gamma_aux * phi_net(Sp_aux, a_next)
                loss_phi_step = lambda_phi * huber(phi_net(S_aux, A_aux), td_phi)
                loss_phi_step.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(phi_net.parameters(), max_grad_norm)
                opt_phi.step()

        if active_dc:
            for _ in range(max(1, k_pi)):
                opt_pi.zero_grad(set_to_none=True)

                tot, denom = torch.tensor(0.0, device=device), 0
                if use_main_dc:
                    for j, pack in enumerate(caches_main):
                        if pack is None: continue
                        X, A_obs, W, Xp = pack
                        mu = policy(j, X)                   # grad
                        resid = (A_obs - mu).abs()
                        Qmask = _sigmoid_indicator(resid, phi_n)
                        if train_phi and alpha_shape_eff != 0.0:
                            with torch.no_grad():
                                phi_s      = phi_net(X, A_obs)
                                phi_sp_max = max_over_actions_grid(phi_net, Xp, upper, maxq_grid, maxq_chunk)
                                w = torch.clamp(W - alpha_shape_eff * (gamma_aux * phi_sp_max - phi_s), min=0.0)
                        else:
                            w = torch.clamp(W, min=0.0)
                        tot += (w * Qmask * resid).sum(); denom += w.shape[0]
                loss_main_step = tot / max(1, denom) if use_main_dc else torch.tensor(0.0, device=device)
                tot_aux, denom_aux = torch.tensor(0.0, device=device), 0
                for j, pack in enumerate(caches_aux):
                    if pack is None: continue
                    X, A, R2, Sp = pack
                    mu = policy(j, X)                   # grad
                    resid = (A - mu).abs()
                    Qmask = _sigmoid_indicator(resid, phi_n)
                    with torch.no_grad():
                        q_sa     = reward_net(j, X, A)                                                       # <<< CHANGED
                        q_sp_max = max_over_actions_grid_window(reward_net, j, Sp, upper, maxq_grid, maxq_chunk)  # <<< CHANGED
                        r2_tilde = R2 - alpha_aux_shape * (gamma_main * q_pos(q_sp_max) - q_pos(q_sa))
                    tot_aux += (r2_tilde * Qmask * resid).sum(); denom_aux += R2.shape[0]
                loss_aux_step = tot_aux / max(1, denom_aux)

                loss_dist_step = torch.tensor(0.0, device=device)
                if distill_cache and lambda_distill != 0.0:
                    chunk = []
                    for j,(Xj_t, muj_t) in distill_cache.items():
                        pred = policy(j, Xj_t)
                        chunk.append(((pred - muj_t) ** 2).mean())
                    loss_dist_step = torch.stack(chunk).mean()

                loss_pi = loss_main_step + lambda_dc_aux * loss_aux_step + lambda_distill * loss_dist_step
                loss_pi.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                opt_pi.step()

        # ===== eval & early-stopping =====
        l_main, l_phi, l_auxdc, l_dist, l_dc_comb = eval_losses()

        if active_dc:
            if l_dc_comb < best_dc - min_delta:
                best_dc, wait_dc = float(l_dc_comb), 0
            else:
                wait_dc += 1
                if wait_dc >= patience_dc:
                    active_dc = False
                    if verbose: print("[early-stop] freeze DC (policy)")

        # φ_eta
        if active_phi:
            if l_phi < best_phi - min_delta:
                best_phi, wait_phi = float(l_phi), 0
            else:
                wait_phi += 1
                if wait_phi >= patience_phi:
                    active_phi = False
                    if verbose: print("[early-stop] freeze PHI")

        if active_q:
            with torch.no_grad():
                q_sa = qw_net(S_w_val, A_w_val)
                q_spmax = max_over_actions_grid(qw_net, Sp_w_val, upper, maxq_grid, maxq_chunk)
                q_spmax = q_spmax * (~Done_w_val)
                loss_q_eval = huber(q_sa, Rhat_w_val + gamma_main * q_spmax)
            if float(loss_q_eval) < best_q - min_delta:
                best_q, wait_q = float(loss_q_eval), 0
            else:
                wait_q += 1
                if wait_q >= patience_q:
                    active_q = False
                    if verbose: print("[early-stop] freeze Qw")


        if verbose and (ep == 1 or ep == epochs or (ep % print_every == 0)):
            tags = []
            if not active_q:   tags.append("Qw-FROZEN")
            if not active_phi: tags.append("PHI-FROZEN")
            if not active_dc:  tags.append("DC-FROZEN")
            if not train_phi:  tags.append("PHI-DISABLED")
            tagstr = (" [" + ",".join(tags) + "]") if tags else ""
            print(f"[ep {ep:03d}/{epochs}] "
                  f"main={float(l_main):.6f} | auxDC={float(l_auxdc):.6f} | "
                  f"aux(TD)={float(l_phi):.6f} | dc_comb={float(l_dc_comb):.6f}{tagstr}")

        if (not active_q) and (not active_phi) and (not active_dc):
            if verbose: print("All objectives early-stopped. Done.")
            break

    return policy, phi_net, qw_net


def train_dc_with_aux_fast3(
    data, window_num=3,
    phi_n=0.01,
    hidden=(64,64), dmax=5.0, link='sigmoid',
    gamma_main=0.9,
    alpha_aux_shape=1.0,
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=False, upper=5.0,
    max_grad_norm=None, print_every=10,
    lambda_dc_aux=1.0,
    patience_dc=15, patience_q=10, min_delta=1e-8,
    maxq_grid=41, maxq_chunk=8192, policy_init=None,
    reward_hidden=(8, 8), reward_epochs=200,
    qw_hidden=(16, 16), qw_epochs=200,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
):
    del train_val_ratio, train_val_seed
    device = pick_device(device)

    first_key = next(iter(data.keys()))
    state_dim = len(data[first_key][0]["state"][0])
    policy = WindowedDoseNet(window_num, state_dim, hidden=hidden, dmax=dmax, link=link).to(device)
    if policy_init is not None:
        policy.load_state_dict(policy_init, strict=False)
    qw_net = QwNet(state_dim, hidden=qw_hidden).to(device)

    opt_q = optim.Adam(qw_net.parameters(), lr=lr, weight_decay=weight_decay)
    opt_pi = optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)
    huber = nn.SmoothL1Loss(reduction='mean')

    # ---------- stage 1: RewardNet ----------
    reward_net = train_reward_model(
        data, window_num, state_dim, device,
        hidden=reward_hidden,
        lr=lr,
        weight_decay=weight_decay,
        epochs=reward_epochs,
        print_every=max(1, min(print_every, reward_epochs)),
        patience=10,
        min_delta=min_delta,
        verbose=verbose,
    )
    reward_net.eval()
    for p in reward_net.parameters():
        p.requires_grad_(False)

    # ---------- stage 2: train QwNet ----------
    S_w, A_w, Sp_w, Rhat_w, Done_w = build_main_td_from_reward_model(
        data, reward_net, window_num, device
    )

    best_q, wait_q = float('inf'), 0
    best_q_state = None
    for ep in range(1, qw_epochs + 1):
        opt_q.zero_grad(set_to_none=True)
        q_sa = qw_net(S_w, A_w)
        with torch.no_grad():
            q_spmax = max_over_actions_grid(qw_net, Sp_w, upper, maxq_grid, maxq_chunk)
            q_spmax = q_spmax * (~Done_w)
            td_q = Rhat_w + gamma_main * q_spmax
        loss_q = huber(q_sa, td_q)
        loss_q.backward()
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(qw_net.parameters(), max_grad_norm)
        opt_q.step()

        cur_q = float(loss_q.detach().cpu())

        if cur_q < best_q - min_delta:
            best_q, wait_q = cur_q, 0
            best_q_state = deepcopy(qw_net.state_dict())
        else:
            wait_q += 1
            if wait_q >= patience_q:
                if verbose:
                    print("[fast3] Qw early-stopped.")
                break

        if verbose and (ep == 1 or ep == qw_epochs or ep % print_every == 0):
            print(f"[fast3-qw {ep:03d}/{qw_epochs}] loss_q={cur_q:.6f}")

    if best_q_state is not None:
        qw_net.load_state_dict(best_q_state)
    qw_net.eval()
    for p in qw_net.parameters():
        p.requires_grad_(False)

    # ---------- stage 3: train policy with aux-DC only ----------
    caches_aux = pack_aux_rewards_for_dc_with_next_patient_loss(data, window_num, device=device)

    best_aux, wait_dc = float('inf'), 0
    best_pi_state = None
    diag_enabled = _smooth_diag_enabled()
    diag_every = _smooth_diag_every(print_every)
    if diag_enabled:
        _print_policy_diag(
            "reward_shaping_pi",
            0,
            None,
            None,
            _flat_cache_delta_stats(policy, caches_aux, phi_n),
        )

    for ep in range(1, epochs + 1):
        opt_pi.zero_grad(set_to_none=True)

        tot_aux = torch.tensor(0.0, device=device)
        for j, pack in enumerate(caches_aux):
            if pack is None:
                continue
            X, A, R2, Sp, W = pack
            mu = policy(j, X)
            bartlett = smooth_bartlett_loss(A, mu, phi_n, eta=SMOOTH_BARTLETT_ETA)
            with torch.no_grad():
                q_sa = qw_net(X, A)
                q_sp_max = max_over_actions_grid(qw_net, Sp, upper, maxq_grid, maxq_chunk)
                r2_tilde = torch.clamp(
                    R2 - alpha_aux_shape * (gamma_main * q_pos(q_sp_max) - q_pos(q_sa)),
                    min=1e-6,
                )
                if verbose and ep == 1 and j == 0 and R2.numel() > 0:
                    print(f"aux_reward={float(R2[0].item()):.3f}")
                    print(f"aux_reward_shaped={float(r2_tilde[0].item()):.3f}")

            tot_aux += (W * r2_tilde * bartlett).sum()

        loss_aux = lambda_dc_aux * tot_aux
        loss_aux.backward()
        grad_norm = _policy_grad_norm(policy.parameters()) if diag_enabled else None
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        opt_pi.step()

        cur_aux = float(loss_aux.detach().cpu())
        if diag_enabled and (ep == 1 or ep % diag_every == 0):
            _print_policy_diag(
                "reward_shaping_pi",
                ep,
                cur_aux,
                grad_norm,
                _flat_cache_delta_stats(policy, caches_aux, phi_n),
            )

        if cur_aux < best_aux - min_delta:
            best_aux, wait_dc = cur_aux, 0
            best_pi_state = deepcopy(policy.state_dict())
        else:
            wait_dc += 1
            if wait_dc >= patience_dc:
                if verbose:
                    print("[fast3] policy early-stopped.")
                break

        if verbose and (ep == 1 or ep == epochs or ep % print_every == 0):
            print(f"[fast3-pi {ep:03d}/{epochs}] auxDC={cur_aux:.6f}")

    if best_pi_state is not None:
        policy.load_state_dict(best_pi_state)

    return policy, qw_net


def train_dc_aux_only(
    data, 
    window_num=3,
    phi_n=0.01,
    hidden=(64,64), dmax=5.0, link='sigmoid',
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=False,
    max_grad_norm=None, print_every=10,
    beta_qmask=50.0,
    lambda_distill=0.0,
    teacher_dict=None,
    patience=15, min_delta=1e-8,
    k_pi=1,reward_choose="aux" ,policy_init=None,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
):
    device = pick_device(device)
    del train_val_ratio, train_val_seed

    first_key = next(iter(data.keys()))
    state_dim = len(data[first_key][0]["state"][0])
    policy = WindowedDoseNet(
        window_num, state_dim, hidden=hidden, dmax=dmax, link=link
    ).to(device)
    if policy_init is not None:
        policy.load_state_dict(policy_init, strict=False)
    opt_pi = optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)

    caches_aux = pack_aux_rewards_for_patient_loss(
        data, window_num, device, reward_choose=reward_choose
    )

    distill_cache = {}
    if (teacher_dict is not None) and (lambda_distill > 0):
        for j in range(window_num):
            pack = caches_aux[j]
            if pack is None:
                continue
            Xj_t = pack[0]  # X
            Xj = Xj_t.detach().cpu().numpy()
            if isinstance(teacher_dict.get(j), tuple):
                svr, _ = teacher_dict[j]
                muj = svr.predict(Xj).astype(np.float32)
            else:
                muj = np.asarray(teacher_dict[j], dtype=np.float32)
            if muj.shape[0] != Xj.shape[0]:
                raise ValueError(f"distill target shape mismatch at window {j}: {muj.shape[0]} vs {Xj.shape[0]}")
            distill_cache[j] = (Xj_t, torch.tensor(muj, dtype=torch.float32, device=device))

    best, wait = float('inf'), 0
    diag_enabled = _smooth_diag_enabled()
    diag_every = _smooth_diag_every(print_every)
    diag_label = "aux_only" if reward_choose == "aux" else "full_step"
    if diag_enabled:
        _print_policy_diag(
            diag_label,
            0,
            None,
            None,
            _flat_cache_delta_stats(policy, caches_aux, phi_n),
        )

    stop_training = False
    for ep in range(1, epochs+1):
        for _ in range(max(1, k_pi)):
            opt_pi.zero_grad(set_to_none=True)

            tot = torch.tensor(0.0, device=device)
            for j, pack in enumerate(caches_aux):
                if pack is None: 
                    continue
                X, A_obs, R2, W = pack
                mu    = policy(j, X)
                bartlett = smooth_bartlett_loss(A_obs, mu, phi_n, eta=SMOOTH_BARTLETT_ETA)
                tot  += (W * R2 * bartlett).sum()
            loss_main = tot

            loss_dist = torch.tensor(0.0, device=device)
            if distill_cache and lambda_distill != 0.0:
                chunk = []
                for j, (Xj_t, muj_t) in distill_cache.items():
                    pred = policy(j, Xj_t)
                    chunk.append(((pred - muj_t) ** 2).mean())
                loss_dist = torch.stack(chunk).mean()

            loss_pi = loss_main + lambda_distill * loss_dist
            loss_pi.backward()
            grad_norm = _policy_grad_norm(policy.parameters()) if diag_enabled else None

            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)

            opt_pi.step()

            cur = float(loss_pi.detach().cpu())
            if diag_enabled and (ep == 1 or ep % diag_every == 0):
                _print_policy_diag(
                    diag_label,
                    ep,
                    cur,
                    grad_norm,
                    _flat_cache_delta_stats(policy, caches_aux, phi_n),
                )

            improved = (cur < best - min_delta)
            if improved:
                best, wait = cur, 0
                best_state = {k: v.detach().cpu() for k,v in policy.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    if verbose: print("[early-stop] freeze policy (aux-only)")
                    stop_training = True
                    break

        if verbose and (ep == 1 or ep == epochs or (ep % print_every == 0)):
            print(f"[ep {ep:03d}/{epochs}] auxDC={float(loss_main):.6f} "
                  f"| distill={float(loss_dist):.6f} "
                  f"| total={float(loss_pi):.6f}")
        if stop_training:
            break

    if 'best_state' in locals():
        policy.load_state_dict({k: v.to(device) for k,v in best_state.items()})

    return policy

def dc_teacher_svr(
    X, A, W,
    phi=0.1,
    C=10.0, epsilon=0.05, gamma=0.5,
    max_dc_iter=8, tol=1e-3, verbose=False,
    mu_init=None,
    clip_range=None
):
    X = np.asarray(X); A = np.asarray(A); W = np.asarray(W)

    if mu_init is not None:
        mu_prev = np.asarray(mu_init, dtype=float)
        if clip_range is not None:
            lo, hi = clip_range
            mu_prev = np.clip(mu_prev, lo, hi)
        svr = SVR(C=C, epsilon=epsilon, kernel='rbf', gamma=gamma)
    else:
        svr = SVR(C=C, epsilon=epsilon, kernel='rbf', gamma=gamma)
        svr.fit(X, A, sample_weight=W)
        mu_prev = svr.predict(X)

    for t in range(max_dc_iter):
        r = np.abs(A - mu_prev)
        w = np.clip(1.0 - r / phi, 0.0, 1.0) * W
        if w.sum() <= 1e-8:
            if verbose: print("[teacher] all weights zero; stop.")
            break

        svr = SVR(C=C, epsilon=epsilon, kernel='rbf', gamma=gamma)
        svr.fit(X, A, sample_weight=w)
        mu_new = svr.predict(X)

        if clip_range is not None:
            lo, hi = clip_range
            mu_new = np.clip(mu_new, lo, hi)

        diff = np.max(np.abs(mu_new - mu_prev))
        if verbose:
            act_ratio = (w > 0).mean()
            if verbose:
                print(f"[teacher] iter {t+1}: max|Δμ|={diff:.4e}, act_ratio={act_ratio:.3f}")

        mu_prev = mu_new
        if diff < tol:
            break

    return svr, mu_prev  # mu_star

def train_dc_svr_only(
    data, window_num=5,
    phi=0.1, C=10., epsilon=0.05, gamma=0.5,
    max_dc_iter=8, tol=1e-3, clip_range=(0., 5.),
    verbose=False
):
    teacher_models = {}

    for j in range(window_num):
        X, A, W = collect_window_arrays(data, j)
        if verbose:
            print(f"\n=== window {j}:  X={X.shape},  A={A.shape}")

        svr_j, _ = dc_teacher_svr(
            X, A, W,
            phi=phi, C=C, epsilon=epsilon, gamma=gamma,
            max_dc_iter=max_dc_iter, tol=tol,
            clip_range=clip_range, verbose=verbose
        )
        teacher_models[j] = svr_j

    return teacher_models

def pack_aux_step_samples(data, j):
    Xs, As, R2s = [], [], []
    for pid in data.keys():
        if j >= len(data[pid]): 
            continue
        S  = np.asarray(data[pid][j]["state"],       dtype=float)  # (k,d)
        A  = np.asarray(data[pid][j]["drug_dosage"], dtype=float)  # (k,)
        R2 = np.asarray(data[pid][j]["reward2"],     dtype=float)  # (k,)
        Xs.append(S); As.append(A); R2s.append(R2)
    if not Xs:
        return None
    X = np.vstack(Xs).astype(np.float32)
    A = np.concatenate(As).astype(np.float32)
    R2= np.concatenate(R2s).astype(np.float32)
    return X, A, R2

def train_aux_dc_svr_only(
    data,
    window_num,
    lower=0.0, upper=5.0,
    phi=0.1,
    C=5.0, epsilon=0.03, gamma=0.5,
    max_dc_iter=8, tol=1e-3, verbose=False,
    weight_floor=1e-6,
    use_relu=True,
    norm_weights=True
):
    models = {}
    info   = {}

    for j in range(window_num):
        pack = pack_aux_step_samples(data, j)
        if pack is None:
            if verbose: print(f"[aux-DC-SVR] window {j}: no data, skip.")
            continue
        X, A, R2 = pack

        if use_relu:
            W = np.maximum(R2, 0.0)
        else:
            W = np.abs(R2)
        if np.sum(R2 > 0) == 0:
            if verbose:
                print(f"[aux-DC-SVR] window {j}: no positive aux reward, using uniform weights.")
            W = np.ones_like(R2, dtype=np.float32)
        W = W.astype(np.float32)
        W[W < weight_floor] = weight_floor

        if norm_weights and W.mean() > 0:
            W = W / W.mean()

        svr, mu_star = dc_teacher_svr(
            X, A, W,
            phi=phi,
            C=C, epsilon=epsilon, gamma=gamma,
            max_dc_iter=max_dc_iter, tol=tol, verbose=verbose,
            mu_init=None, clip_range=(lower, upper)
        )
        models[j] = svr
        info[j]   = {"W_raw": R2, "W_used": W, "mu_star": mu_star}

        if verbose:
            print(f"[aux-DC-SVR] window {j}: trained with N={len(A)}")

    return models, info
