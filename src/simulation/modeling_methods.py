from contextlib import nullcontext
import os
import random
from copy import deepcopy

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from scipy.stats import norm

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

def phi_rule(n: int) -> float:
    return max(0.6, 1.2 * (200.0 / n) ** 0.25)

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


def reject_accept_batch(phi, a, dim, batch=256, rng=None, max_tries=50):
    rng = np.random.default_rng() if rng is None else rng
    v = phi * (a + 1.0) + a / dim

    for _ in range(max_tries):
        props = rng.random((batch, dim))                 # U(0,1)
        numer = np.exp(-props) @ v                       # (batch,)
        denom = props.sum(axis=1) * (a + 1.0) + a        # (batch,)
        alpha = np.minimum(1.0, numer / denom)           # (batch,)
        u = rng.random(batch)
        idx = np.where(u <= alpha)[0]
        if idx.size:
            return props[idx[0]]
    return props[0]

def sample_action(d, lower=0,upper=5,rng=None):
    rng = np.random.default_rng() if rng is None else rng
    d   = np.asarray(d, dtype=float).ravel()       
    inner = rng.random(size=d.shape) < 0.8

    a = np.empty_like(d)
    a[inner]  = rng.uniform(np.maximum(lower,d[inner]  - 1), np.minimum(upper,d[inner]  + 1))
    a[~inner] = rng.uniform(np.maximum(lower,d[~inner] - 1.5), np.minimum(upper,d[~inner] + 1.5))

    np.clip(a, 0.0, 5.0, out=a)
    a_arr = np.asarray(a, dtype=float).reshape(-1)
    return float(a_arr[0])


def transition(s, a, upper=5, rng=None, discrete: bool = True):
    rng = np.random.default_rng() if rng is None else rng
    dim = len(s)
    if discrete:
        a = round(float(a)) + 1
    else:
        a = float(a)
    s = (s + 1) / 2
    next_state = reject_accept_batch(s, a, dim, rng=rng)
    return next_state * 2 - 1


    
    

def idr(X, aux=True, test=False, overlap=1, linear=False, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    X = np.asarray(X)
    bias=0.3/overlap
    
    if linear:
        sum = X[0] + X[1] + X[3] + 2.5
    else:
        sum = X[0] + 3*(X[1]**2)+sigmoid(X[3])+sigmoid(X[4])+sigmoid(X[5])#-0.5*bias
    sum2=X[0]+3*(X[1]**2)*overlap+3/2+(X[3]+X[4]+X[5])/4
    if test==True:
        return sum
    if aux==False:
        return sum + rng.uniform(-0.3,0.3)
    else:
        return sum + rng.uniform(-0.3/overlap,0.3/overlap)


def generate_value_diff(rng=None, window_num: int | None = None):
    rng = np.random.default_rng() if rng is None else rng
    max_steps = 5 if window_num is None else max(1, int(window_num))
    candidates = np.array([1, 2, 3, 4, 5][:max_steps], dtype=int)
    probs = np.array([0.3, 0.25, 0.2, 0.15, 0.1][:max_steps], dtype=float)
    probs = probs / probs.sum()
    n = int(rng.choice(candidates, p=probs))
    return [{'value_diff': 0} for _ in range(n)]


def get_reward(beta, M, action, mu, sigma, a, b, c, overlap=1,test=False, aux=False):
    diff = abs(float(action) - float(mu))
    bin = 0.3

    if aux:
        if diff < bin:
            diff = 0.0
        Q = beta @ M.T + 20.0 * norm.sf(diff)
    else:
        if diff < bin:
            diff = 0.1
        Q = beta @ M.T + 1 / abs(diff)

    return Q

def set_seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Avoid probing CUDA at import time. Runtime code should resolve the device
# through pick_device() when a model actually needs to move onto hardware.
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


def get_data(
    N,
    dim,
    seed,
    Beta,
    Beta2,
    window_num=3,
    sigma=1.0,
    lower=0.0,
    upper=5.0,
    c=10.0,
    phi_n=0.1,
    overlap=1,
    setting="hete",
    link="sigmoid",
    linear=False,
    rng=None,
):
    set_seed_all(seed)
    rng = np.random.default_rng(seed) if rng is None else rng

    true_w = np.zeros((window_num, dim))
    true_w[:, 0:5] = rng.uniform(-1.0, 1.0, (window_num, 5))

    ps0  = rng.uniform(-1.0, 1.0, (N, dim))
    data = {i: generate_value_diff(rng, window_num=window_num) for i in range(N)}

    for i in range(N):
        s = ps0[i]
        for phase in range(len(data[i])):
            entry = {"drug_dosage": [], "d_opt": [],"d_opt_aux": [], "state": [], "reward": [], "reward2": []}
            num_steps = 5
            reward_acc = []

            for _ in range(num_steps):
                d_opt = idr(s, aux=False, overlap=overlap, linear=linear, rng=rng)
                d_opt = float(np.clip(d_opt, lower, upper))
                a = sample_action(d_opt, lower=lower, upper=upper, rng=rng)

                # entry["drug_dosage"].append(a)
                entry["d_opt"].append(d_opt)

                entry["state"].append(s)

                
                d_opt2 = idr(s, aux=True, overlap=overlap, linear=linear, rng=rng)
                d_opt2 = float(np.clip(d_opt2, lower, upper))
                
                entry["drug_dosage"].append(a)
                entry["d_opt_aux"].append(d_opt2)
                r  = get_reward(Beta[phase, :], s, a, d_opt, sigma, lower, upper, c=c,overlap=overlap, test=False, aux=False)
                r2=get_reward(Beta2[phase, :], s, a, d_opt2, sigma, lower, upper, c=c, overlap=overlap,test=False, aux=True)
                
                entry["reward"].append(r)
                entry["reward2"].append(r2)
                reward_acc.append(r)

                if not (phase == len(data[i]) - 1 and _ == num_steps - 1):
                    s = transition(s, a, upper=upper, rng=rng)

            entry["drug_dosage"] = np.asarray(entry["drug_dosage"], dtype=float)
            entry["d_opt"]       = np.asarray(entry["d_opt"], dtype=float)
            entry["d_opt_aux"]       = np.asarray(entry["d_opt_aux"], dtype=float)
            entry["reward"]      = np.asarray(entry["reward"], dtype=float)
            entry["reward2"]     = np.asarray(entry["reward2"], dtype=float)
            entry["value_diff"]  = float(np.sum(reward_acc))
            entry["state"]       = np.vstack(entry["state"])  # [T, dim]

            data[i][phase] = entry

    return data, Beta, Beta2, true_w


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
