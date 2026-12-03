import numpy as np
from sklearn import linear_model
import os
import random
from sklearn.svm import SVR
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from copy import deepcopy
from sklearn.svm import SVR

torch.backends.mps.is_available()
device = torch.device("mps")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline     import make_pipeline
import os, math, random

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
        torch.use_deterministic_algorithms(True)
        try:
            torch.set_deterministic_debug_mode("warn")
        except Exception:
            pass

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def phi_schedule(N: int, phi_base: float = 1.2, N_base: int = 200,
                 phi_min: float = 0.6) -> float:
    """
    Theorem-motivated finite-sample bandwidth schedule:
        phi_N = max(phi_min, phi_base * (N_base / N)**0.25)
    """
    if int(N) <= 0:
        raise ValueError("N must be positive.")
    return max(float(phi_min), float(phi_base) * (float(N_base) / float(N)) ** 0.25)


SMOOTH_BARTLETT_ETA = 5.0
SMOOTH_BARTLETT_EPSILON = 0.05


def sigmoid_bartlett_tail_loss(action, pred, phi, eta=5.0, rho_tail=0.05, tau_abs=0.0):
    """
    Smooth Bartlett-type loss with a small linear tail.

    Hard Bartlett target:
        min(|A - f(X)|, phi) / phi**2

    Smooth tail version:
        (1 / phi) * [(1-rho_tail) c_eta(s) + rho_tail s],
        where
            s = |A - f(X)| / phi
            c_eta(s) = [softplus(eta) - softplus(eta*(1-s))] / eta

    Important:
        Do NOT multiply this output by an additional 1 / phi**2.
    """
    phi_t = torch.as_tensor(phi, dtype=pred.dtype, device=pred.device)
    if torch.any(phi_t <= 0):
        raise ValueError("phi must be positive.")
    eta_t = torch.as_tensor(eta, dtype=pred.dtype, device=pred.device)
    rho_t = torch.as_tensor(rho_tail, dtype=pred.dtype, device=pred.device)

    err = action - pred

    if tau_abs is not None and tau_abs > 0:
        tau_t = torch.as_tensor(tau_abs, dtype=pred.dtype, device=pred.device)
        delta = torch.sqrt(err.pow(2) + tau_t.pow(2)) - tau_t
    else:
        delta = torch.abs(err)

    s = delta / phi_t
    c_eta = (F.softplus(eta_t) - F.softplus(eta_t * (1.0 - s))) / eta_t

    return ((1.0 - rho_t) * c_eta + rho_t * s) / phi_t


def smooth_bartlett_loss(
    action,
    pred,
    phi,
    eta=SMOOTH_BARTLETT_ETA,
    rho_tail=SMOOTH_BARTLETT_EPSILON,
    tau_abs=0.0,
    tau=None,
    epsilon=None,
):
    if tau is not None:
        tau_abs = tau
    if epsilon is not None:
        rho_tail = epsilon
    return sigmoid_bartlett_tail_loss(
        action=action,
        pred=pred,
        phi=phi,
        eta=eta,
        rho_tail=rho_tail,
        tau_abs=tau_abs,
    )


def _smooth_diag_enabled():
    return os.environ.get("POLICY_SMOOTH_DIAG", "0").lower() in {"1", "true", "yes", "on"}


def _smooth_diag_every(print_every):
    try:
        return max(1, int(print_every))
    except Exception:
        return 10


def _policy_grad_norm(parameters):
    total_sq = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach()
        total_sq += float(torch.sum(g * g).detach().cpu())
    return math.sqrt(total_sq)


def _model_l2_penalty(model):
    penalty = None
    for p in model.parameters():
        term = torch.sum(p.pow(2))
        penalty = term if penalty is None else penalty + term
    if penalty is None:
        return torch.tensor(0.0)
    return penalty


@torch.no_grad()
def _flat_cache_delta_stats(policy, caches, phi):
    deltas = []
    device = next(policy.parameters()).device
    for j, pack in enumerate(caches):
        if pack is None:
            continue
        X, A = pack[0], pack[1]
        if not torch.is_tensor(X):
            X = torch.tensor(X, dtype=torch.float32, device=device)
        if not torch.is_tensor(A):
            A = torch.tensor(A, dtype=torch.float32, device=device)
        if X.ndim == 3:
            B, T, D = X.shape
            pred = policy(j, X.reshape(B * T, D)).reshape(B, T)
        else:
            pred = policy(j, X)
        deltas.append(torch.abs(A - pred).reshape(-1).detach().cpu())
    if not deltas:
        return {"n": 0, "phi": float(phi)}
    d = torch.cat(deltas)
    return {
        "n": int(d.numel()),
        "phi": float(phi),
        "inside_rate": float((d <= float(phi)).float().mean()),
        "delta_mean": float(d.mean()),
        "delta_median": float(d.median()),
        "delta_q10": float(torch.quantile(d, 0.10)),
        "delta_q90": float(torch.quantile(d, 0.90)),
    }


def _print_policy_diag(label, epoch, loss, grad_norm, stats):
    msg = (
        f"[diag:{label} ep={epoch}] "
        f"n={stats.get('n', 0)} phi={stats.get('phi', float('nan')):.4f} "
        f"inside={stats.get('inside_rate', float('nan')):.3f} "
        f"delta_mean={stats.get('delta_mean', float('nan')):.4f} "
        f"delta_med={stats.get('delta_median', float('nan')):.4f}"
    )
    if loss is not None:
        msg += f" loss={float(loss):.6f}"
    if grad_norm is not None:
        msg += f" grad={float(grad_norm):.4f}"
    print(msg)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(64, 64), out_dim=1):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class WindowedDoseNet(nn.Module):
    def __init__(self, window_num, in_dim, hidden=(64, 64), dmax=5.0, link="sigmoid"):
        super().__init__()
        self.window_num = window_num
        self.dmax = float(dmax)
        self.link = link
        self.heads = nn.ModuleList([MLP(in_dim, hidden, 1) for _ in range(window_num)])

    def _squash(self, z):
        if self.link == "sigmoid":
            return self.dmax * torch.sigmoid(z)
        if self.link == "tanh":
            return 0.5 * self.dmax * (torch.tanh(z) + 1.0)
        if self.link == "softsign":
            return 0.5 * self.dmax * (z / (1.0 + z.abs()) + 1.0)
        if self.link == "arctan":
            return self.dmax / math.pi * (torch.atan(z) + math.pi / 2.0)
        if self.link == "softplus":
            return self.dmax * (1.0 - torch.exp(-torch.log1p(torch.exp(z))))
        if self.link == "sin_tanh":
            return 0.5 * self.dmax * (torch.sin(math.pi / 2.0 * torch.tanh(z)) + 1.0)
        if self.link == "cub_sigmoid":
            return self.dmax * torch.sigmoid(z ** 3)
        if self.link == "probit":
            return self.dmax * (0.5 * (1.0 + torch.erf(z / math.sqrt(2.0))))
        raise ValueError(f"unknown link: {self.link}")

    def forward(self, j, X):
        z = self.heads[j](X).squeeze(-1)  # [N]
        return self._squash(z)


def pack_window_rewards_for_patient_loss(data, window_num, device, reward_override=None):
    """Pack window samples with weights matching 1/n sum_i sum_j omega_ij/n_ij sum_t."""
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
            elif reward_choose in {"win", "reward"}:
                R = np.asarray(data[pid][j]["reward"], dtype=float)
            else:
                raise ValueError("reward_choose must be one of {'aux', 'win', 'reward'}")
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
    eta=SMOOTH_BARTLETT_ETA,
    rho_tail=SMOOTH_BARTLETT_EPSILON,
    tau_abs=0.0,
    warm_start_epochs=0,
    warm_start_loss="l1",
):
    device = pick_device(device)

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

    if warm_start_epochs and int(warm_start_epochs) > 0:
        for ep in range(1, int(warm_start_epochs) + 1):
            optimizer.zero_grad(set_to_none=True)
            warm_loss, denom = torch.tensor(0.0, device=device), 0
            for j, pack in enumerate(cache):
                if pack is None:
                    continue
                X, A, _W = pack
                mu = model(j, X)
                if warm_start_loss == "mse":
                    warm_loss = warm_loss + ((mu - A) ** 2).mean()
                else:
                    warm_loss = warm_loss + torch.abs(mu - A).mean()
                denom += 1
            warm_loss = warm_loss / max(1, denom)
            warm_loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            if verbose and (ep == 1 or ep == int(warm_start_epochs)):
                print(f"[warm {ep:03d}/{int(warm_start_epochs)}] imitation={float(warm_loss):.6f}")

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
            term = smooth_bartlett_loss(
                action=A,
                pred=mu,
                phi=phi_n,
                eta=eta,
                rho_tail=rho_tail,
                tau_abs=tau_abs,
            )
            tot = tot + (W * term).sum()
        loss = tot
        if lambda_n != 0:
            loss = loss + 0.5 * lambda_n * _model_l2_penalty(model)
        return loss

    for t in range(max_iter):
        optimizer.zero_grad(set_to_none=True)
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

def transition_many(S, A, upper=5.0, rng=None, batch=256, max_tries=50):
    rng = np.random.default_rng() if rng is None else rng
    S = np.asarray(S, dtype=float)
    A = np.asarray(A, dtype=float)
    N, D = S.shape

    S01 = (S + 1.0) / 2.0
    a_int = np.round(A).astype(int) + 1

    out = np.empty_like(S01)
    done = np.zeros(N, dtype=bool)

    v_all = S01 * (a_int[:, None] + 1.0) + (a_int[:, None] / D)  # [N,D]

    tries = 0
    while not np.all(done) and tries < max_tries:
        idx = np.where(~done)[0]
        m = idx.size
        props = rng.random((batch, m, D))
        numer = np.exp(-props) * v_all[idx][None, :, :]          # [batch,m,D]
        numer = numer.sum(axis=2)                                 # [batch,m]
        denom = props.sum(axis=2) * (a_int[idx][None, :] + 1.0) + a_int[idx][None, :]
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
            elif reward_choose=="win":
                r = np.asarray(data[pid][j]["reward"], dtype=float)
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
def pack_aux_rewards_for_dc(data, window_num, device):
    caches = []
    for j in range(window_num):
        X_list, A_list, R2_list = [], [], []
        for pid in data.keys():
            if j >= len(data[pid]): 
                continue
            S  = np.asarray(data[pid][j]["state"],      dtype=float)   # [k,d]
            A  = np.asarray(data[pid][j]["drug_dosage"],dtype=float)   # [k]
            r2 = np.asarray(data[pid][j]["reward2"],    dtype=float)   # [k]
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

def build_aux_td_tuples(data,reward_choose="aux"):
    S_list, A_list, Sp_list, R_list, J_list = [], [], [], [], []
    for pid in data.keys():
        for j in range(len(data[pid])):
            S = np.asarray(data[pid][j]["state"],   dtype=float)    # [k,d]
            A = np.asarray(data[pid][j]["drug_dosage"], dtype=float)  # [k]
            if reward_choose=="aux":
                r = np.asarray(data[pid][j]["reward2"], dtype=float)    # [k]
            elif reward_choose=="win":
                r = np.asarray(data[pid][j]["reward"], dtype=float)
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
    phi_n=1.0,
    hidden=(64,64), dmax=5.0, link='sigmoid',
    gamma_aux=0.9, alpha_shape=0.1,
    lambda_phi=1.0,
    lambda_distill=0.0,
    teacher_dict=None,
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=False, upper=5.0,
    max_grad_norm=None, print_every=10,
    lambda_dc_aux=1.0,
    k_phi=1,
    k_pi=1,
    patience_dc=15,
    patience_phi=15,
    min_delta=1e-8  ,
    maxq_grid=41, maxq_chunk=8192, reward_choose="aux", policy_init=None,
    eta=5.0, rho_tail=0.05, tau_abs=0.0
):
    device = pick_device(device)

    first_key = next(iter(data.keys()))
    state_dim = len(data[first_key][0]["state"][0])
    policy = WindowedDoseNet(window_num, state_dim, hidden=hidden, dmax=dmax, link=link).to(device)
    if policy_init is not None:
        policy.load_state_dict(policy_init, strict=False)
    phi_net = AuxPhiNet(state_dim, hidden=hidden).to(device)

    opt_phi = optim.Adam(phi_net.parameters(), lr=lr, weight_decay=weight_decay)
    opt_pi  = optim.Adam(policy.parameters(),  lr=lr, weight_decay=weight_decay)
    huber = nn.SmoothL1Loss(reduction='mean')

    S_all, A_all, Sp_all, Raux_all, J_all = build_aux_td_tuples(data,reward_choose=reward_choose)
    S_t  = torch.tensor(S_all,   dtype=torch.float32, device=device)
    A_t  = torch.tensor(A_all,   dtype=torch.float32, device=device)
    Sp_t = torch.tensor(Sp_all,  dtype=torch.float32, device=device)
    R_t  = torch.tensor(Raux_all,dtype=torch.float32, device=device)
    J_t  = torch.tensor(J_all,   dtype=torch.long,    device=device)

    caches = pack_windows_for_dc(data, window_num, device=device, upper=upper)

    aux_dc_caches = pack_aux_rewards_for_dc(data, window_num, device=device)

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
        for j, pack in enumerate(caches):
            if pack is None: continue
            X, A_obs, W, Xp = pack
            mu      = policy(j, X)
            mu_next = policy(j, Xp)
            loss_term = sigmoid_bartlett_tail_loss(
                action=A_obs,
                pred=mu,
                phi=phi_n,
                eta=eta,
                rho_tail=rho_tail,
                tau_abs=tau_abs,
            )
            phi_s      = phi_net(X, A_obs)                                             # [N]
            phi_sp_max = max_phi_over_actions_grid(phi_net, Xp, upper, maxq_grid, maxq_chunk)  # [N]

            shape = alpha_shape * (gamma_aux * phi_sp_max - phi_s)
            w     = torch.clamp(W - shape, min=0.0)
            tot  += (w * loss_term).mean()
            denom += 1
        loss_main = tot / max(1, denom)

        # aux TD
        a_next = torch.empty_like(A_t)
        for j in range(window_num):
            mask = (J_t == j)
            if mask.any():
                a_next[mask] = policy(j, Sp_t[mask])
        phi_sa   = phi_net(S_t,  A_t)
        phi_spap = phi_net(Sp_t, a_next)
        td_target = R_t + gamma_aux * phi_spap
        loss_phi  = huber(phi_sa, td_target)

        # aux-DC
        tot_auxdc, denom_auxdc = torch.tensor(0.0, device=device), 0
        for j, pack in enumerate(aux_dc_caches):
            if pack is None: continue
            X_r2, A_r2, R2 = pack
            mu_r2  = policy(j, X_r2)
            loss_term = sigmoid_bartlett_tail_loss(
                action=A_r2,
                pred=mu_r2,
                phi=phi_n,
                eta=eta,
                rho_tail=rho_tail,
                tau_abs=tau_abs,
            )
            tot_auxdc += (R2 * loss_term).mean()
            denom_auxdc += 1
        loss_auxdc = tot_auxdc / max(1, denom_auxdc)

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
                    loss_term = sigmoid_bartlett_tail_loss(
                        action=A_obs,
                        pred=mu,
                        phi=phi_n,
                        eta=eta,
                        rho_tail=rho_tail,
                        tau_abs=tau_abs,
                    )
                    with torch.no_grad():
                        mu_next = policy(j, Xp)
                        phi_s  = phi_net(X,  mu)
                        phi_sp = phi_net(Xp, mu_next)
                        shape  = alpha_shape * (gamma_aux * phi_sp - phi_s)
                        w      = torch.clamp(W - shape,min=0)
                    tot   += (w * loss_term).mean()
                    
                    denom += 1
                loss_main_step = tot / max(1, denom)

                # aux-DC
                tot_auxdc, denom_auxdc = torch.tensor(0.0, device=device), 0
                for j, pack in enumerate(aux_dc_caches):
                    if pack is None: continue
                    X_r2, A_r2, R2 = pack
                    mu_r2  = policy(j, X_r2)
                    loss_term = sigmoid_bartlett_tail_loss(
                        action=A_r2,
                        pred=mu_r2,
                        phi=phi_n,
                        eta=eta,
                        rho_tail=rho_tail,
                        tau_abs=tau_abs,
                    )
                    tot_auxdc += (R2 * loss_term).mean()
                    denom_auxdc += 1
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

def _split_train_validation_data(data, val_ratio=0.0, split_seed=None):
    if val_ratio is None or float(val_ratio) <= 0.0 or len(data) <= 1:
        return data, {}
    pids = list(data.keys())
    train_ids, val_ids = train_test_split(
        pids,
        test_size=float(val_ratio),
        random_state=split_seed,
    )
    return {pid: data[pid] for pid in train_ids}, {pid: data[pid] for pid in val_ids}


def train_reward_model(
    data,
    window_num,
    state_dim,
    device,
    hidden=(8,8),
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
    train_data, val_data = _split_train_validation_data(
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
            cur = float((val_total / val_denom).detach().cpu()) if val_denom else float(loss.detach().cpu())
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


def _is_bootstrap_patient_id(pid) -> bool:
    return "__boot" in str(pid)


def _action_codes(actions):
    return np.clip(np.rint(np.asarray(actions, dtype=float)), 0, 5).astype(int)


def _collect_action_model_arrays(data, window_num, original_only=False):
    Xs, As = [], []
    for pid, windows in data.items():
        if original_only and _is_bootstrap_patient_id(pid):
            continue
        for entry in windows[:window_num]:
            S = np.asarray(entry["state"], dtype=float)
            A = _action_codes(entry["drug_dosage"])
            n = min(S.shape[0], A.shape[0])
            if n == 0:
                continue
            Xs.append(S[:n])
            As.append(A[:n])
    if not Xs:
        return None, None
    return np.vstack(Xs), np.concatenate(As)


def _propensity_weight_caches(
    data,
    window_num,
    device,
    propensity_weighting="none",
    p_min=1e-3,
    clip=10.0,
):
    """Stabilized inverse behavior-propensity weights aligned with window packs."""
    if propensity_weighting in {None, "none"}:
        return [None for _ in range(window_num)]
    if propensity_weighting != "stabilized_clip10":
        raise ValueError("propensity_weighting must be one of {'none', 'stabilized_clip10'}")

    X_fit, A_fit = _collect_action_model_arrays(data, window_num, original_only=True)
    if X_fit is None or len(np.unique(A_fit)) < 2:
        return [None for _ in range(window_num)]

    model = make_pipeline(
        StandardScaler(),
        linear_model.LogisticRegression(solver="lbfgs", max_iter=2000),
    )
    model.fit(X_fit, A_fit)
    counts = np.bincount(A_fit, minlength=6).astype(float)
    p_marg = counts / max(1.0, counts.sum())
    classes = model.named_steps["logisticregression"].classes_
    class_to_idx = {int(c): k for k, c in enumerate(classes)}

    caches = []
    for j in range(window_num):
        Xs, As = [], []
        for pid, windows in data.items():
            if j >= len(windows):
                continue
            S = np.asarray(windows[j]["state"], dtype=float)
            A = _action_codes(windows[j]["drug_dosage"])
            n = min(S.shape[0], A.shape[0])
            if n == 0:
                continue
            Xs.append(S[:n])
            As.append(A[:n])

        if not Xs:
            caches.append(None)
            continue

        X = np.vstack(Xs)
        A = np.concatenate(As)
        proba = model.predict_proba(X)
        p_hat = np.zeros(A.shape[0], dtype=float)
        for idx, action in enumerate(A):
            cls_idx = class_to_idx.get(int(action))
            p_hat[idx] = proba[idx, cls_idx] if cls_idx is not None else 0.0
        denom = np.maximum(p_hat, float(p_min))
        omega = p_marg[np.clip(A, 0, 5)] / denom
        omega = np.minimum(omega, float(clip))
        caches.append(torch.tensor(omega.astype(np.float32), dtype=torch.float32, device=device))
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
    phi_n=1.0,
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
    eta=5.0, rho_tail=0.05, tau_abs=0.0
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

    # ----- TD tuples -----
    S_aux, A_aux, Sp_aux, R_aux, J_aux = build_aux_td_tuples(data)
    S_aux = torch.tensor(S_aux,  dtype=torch.float32, device=device)
    A_aux = torch.tensor(A_aux,  dtype=torch.float32, device=device)
    Sp_aux= torch.tensor(Sp_aux, dtype=torch.float32, device=device)
    R_aux = torch.tensor(R_aux,  dtype=torch.float32, device=device)
    J_aux = torch.tensor(J_aux,  dtype=torch.long,    device=device)

    S_w, A_w, Sp_w, R_w, J_w = build_main_td_tuples_terminal(data)
    S_w  = torch.tensor(S_w,   dtype=torch.float32, device=device)
    A_w  = torch.tensor(A_w,   dtype=torch.float32, device=device)
    Sp_w = torch.tensor(Sp_w,  dtype=torch.float32, device=device)
    R_w  = torch.tensor(R_w,   dtype=torch.float32, device=device)
    J_w  = torch.tensor(J_w,   dtype=torch.long,    device=device)
    reward_net = train_reward_model(
        data, window_num, state_dim, device,
        hidden=hidden, lr=lr, weight_decay=weight_decay,
        epochs=400, print_every=20, patience=10
    )
    S_w, A_w, Sp_w, Rhat_w, Done_w = build_main_td_from_reward_model(
        data, reward_net, window_num, device
    )

    caches_main = pack_windows_for_dc(data, window_num, device=device, upper=upper)
    caches_aux  = pack_aux_rewards_for_dc_with_next(data, window_num, device=device)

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
        for j, pack in enumerate(caches_main):
            if pack is None: continue
            X, A_obs, W, Xp = pack
            mu = policy(j, X)
            loss_term = sigmoid_bartlett_tail_loss(
                action=A_obs,
                pred=mu,
                phi=phi_n,
                eta=eta,
                rho_tail=rho_tail,
                tau_abs=tau_abs,
            )
            if train_phi and alpha_shape_eff != 0.0:
                phi_s      = phi_net(X, A_obs)
                phi_sp_max = max_over_actions_grid(phi_net, Xp, upper, maxq_grid, maxq_chunk)
                w = torch.clamp(W - alpha_shape_eff * (gamma_aux * phi_sp_max - phi_s), min=0.0)
            else:
                w = torch.clamp(W, min=0.0)
            tot += (w * loss_term).mean(); denom += 1
        loss_main = tot / max(1, denom)
        loss_main=0
        if train_phi:
            a_next = torch.empty_like(A_aux)
            for j in range(window_num):
                mask = (J_aux == j)
                if mask.any():
                    a_next[mask] = policy(j, Sp_aux[mask])
            td_phi = R_aux + gamma_aux * phi_net(Sp_aux, a_next)
            loss_phi = huber(phi_net(S_aux, A_aux), td_phi)
        else:
            loss_phi = torch.tensor(0.0, device=device)

        tot_aux, denom_aux = torch.tensor(0.0, device=device), 0
        for j, pack in enumerate(caches_aux):
            if pack is None: continue
            X, A, R2, Sp = pack
            mu = policy(j, X)
            loss_term = sigmoid_bartlett_tail_loss(
                action=A,
                pred=mu,
                phi=phi_n,
                eta=eta,
                rho_tail=rho_tail,
                tau_abs=tau_abs,
            )
            with torch.no_grad():
                q_sa     = reward_net(j, X, A)                                                       # <<< CHANGED
                q_sp_max = max_over_actions_grid_window(reward_net, j, Sp, upper, maxq_grid, maxq_chunk)  # <<< CHANGED
                r2_tilde = R2 - alpha_aux_shape * (gamma_main * q_pos(q_sp_max) - q_pos(q_sa))
                
            tot_aux  += (r2_tilde * loss_term).mean()
            denom_aux += 1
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
                for j, pack in enumerate(caches_main):
                    if pack is None: continue
                    X, A_obs, W, Xp = pack
                    mu = policy(j, X)                   # grad
                    loss_term = sigmoid_bartlett_tail_loss(
                        action=A_obs,
                        pred=mu,
                        phi=phi_n,
                        eta=eta,
                        rho_tail=rho_tail,
                        tau_abs=tau_abs,
                    )
                    if train_phi and alpha_shape_eff != 0.0:
                        with torch.no_grad():
                            phi_s      = phi_net(X, A_obs)
                            phi_sp_max = max_over_actions_grid(phi_net, Xp, upper, maxq_grid, maxq_chunk)
                            w = torch.clamp(W - alpha_shape_eff * (gamma_aux * phi_sp_max - phi_s), min=0.0)
                    else:
                        w = torch.clamp(W, min=0.0)
                    tot += (w * loss_term).mean(); denom += 1
                loss_main_step = tot / max(1, denom)
                loss_main_step=0
                tot_aux, denom_aux = torch.tensor(0.0, device=device), 0
                for j, pack in enumerate(caches_aux):
                    if pack is None: continue
                    X, A, R2, Sp = pack
                    mu = policy(j, X)                   # grad
                    loss_term = sigmoid_bartlett_tail_loss(
                        action=A,
                        pred=mu,
                        phi=phi_n,
                        eta=eta,
                        rho_tail=rho_tail,
                        tau_abs=tau_abs,
                    )
                    with torch.no_grad():
                        q_sa     = reward_net(j, X, A)                                                       # <<< CHANGED
                        q_sp_max = max_over_actions_grid_window(reward_net, j, Sp, upper, maxq_grid, maxq_chunk)  # <<< CHANGED
                        r2_tilde = R2 - alpha_aux_shape * (gamma_main * q_pos(q_sp_max) - q_pos(q_sa))
                    tot_aux += (r2_tilde * loss_term).mean(); denom_aux += 1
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
                q_sa = qw_net(S_w, A_w)
                q_spmax = max_over_actions_grid(qw_net, Sp_w, upper, maxq_grid, maxq_chunk)
                q_spmax = q_spmax * (~Done_w)
                loss_q_eval = huber(q_sa, Rhat_w + gamma_main * q_spmax)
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
    alpha_sh=None,
    tau_sh=1.0,
    reward_cap_quantile=0.99,
    reward_floor=1e-6,
    use_standardized_shaping=True,
    warm_start_epochs=0,
    warm_start_loss="l1",
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=True, upper=5.0,
    max_grad_norm=None, print_every=10,
    lambda_dc_aux=1.0,
    lambda_win=0.3,
    lambda_sh=1.0,
    patience_dc=15, patience_q=10, min_delta=1e-8,
    maxq_grid=41, maxq_chunk=8192, policy_init=None,
    reward_hidden=(8, 8), reward_epochs=200,
    qw_hidden=(16, 16), qw_epochs=200,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
    propensity_weighting="none",
    propensity_p_min=1e-3,
    propensity_clip=10.0,
    eta=SMOOTH_BARTLETT_ETA,
    rho_tail=SMOOTH_BARTLETT_EPSILON,
    tau_abs=0.0,
):
    del train_val_ratio, train_val_seed
    device = pick_device(device)
    alpha_sh_eff = float(alpha_aux_shape if alpha_sh is None else alpha_sh)
    tau_sh_eff = max(float(tau_sh), 1e-8)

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

    # ---------- stage 3: train policy with primary anchor + shaped aux loss ----------
    caches_aux = pack_aux_rewards_for_dc_with_next_patient_loss(data, window_num, device=device)
    caches_win = pack_window_rewards_for_patient_loss(data, window_num, device=device)
    prop_caches = _propensity_weight_caches(
        data,
        window_num,
        device,
        propensity_weighting=propensity_weighting,
        p_min=propensity_p_min,
        clip=propensity_clip,
    )

    with torch.no_grad():
        aux_chunks, adv_chunks = [], []
        for pack in caches_aux:
            if pack is None:
                continue
            X, A, R2, Sp, _W = pack
            q_sa = qw_net(X, A)
            q_sp_max = max_over_actions_grid(qw_net, Sp, upper, maxq_grid, maxq_chunk)
            advantage = q_sa - gamma_main * q_sp_max
            aux_chunks.append(R2.detach().reshape(-1))
            adv_chunks.append(advantage.detach().reshape(-1))

        if aux_chunks:
            aux_all = torch.cat(aux_chunks)
            adv_all = torch.cat(adv_chunks)
            aux_mu = aux_all.mean()
            aux_sd = aux_all.std(unbiased=False).clamp_min(1e-8)
            adv_mu = adv_all.mean()
            adv_sd = adv_all.std(unbiased=False).clamp_min(1e-8)
            if use_standardized_shaping:
                raw_all = ((aux_all - aux_mu) / aux_sd) + alpha_sh_eff * ((adv_all - adv_mu) / adv_sd)
            else:
                raw_all = aux_all + alpha_sh_eff * adv_all
            shaped_all = F.softplus(raw_all / tau_sh_eff)
            cap = float(torch.quantile(shaped_all.detach().cpu(), float(reward_cap_quantile)))
            cap = max(cap, float(reward_floor))
        else:
            aux_mu = torch.tensor(0.0, device=device)
            aux_sd = torch.tensor(1.0, device=device)
            adv_mu = torch.tensor(0.0, device=device)
            adv_sd = torch.tensor(1.0, device=device)
            cap = 1.0

    def _shaped_reward_weight(X, A, R2, Sp):
        with torch.no_grad():
            q_sa = qw_net(X, A)
            q_sp_max = max_over_actions_grid(qw_net, Sp, upper, maxq_grid, maxq_chunk)
            advantage = q_sa - gamma_main * q_sp_max
            if use_standardized_shaping:
                raw = ((R2 - aux_mu) / aux_sd) + alpha_sh_eff * ((advantage - adv_mu) / adv_sd)
            else:
                raw = R2 + alpha_sh_eff * advantage
            shaped = F.softplus(raw / tau_sh_eff)
            return torch.clamp(shaped, min=float(reward_floor), max=float(cap))

    if warm_start_epochs and int(warm_start_epochs) > 0:
        for ep in range(1, int(warm_start_epochs) + 1):
            opt_pi.zero_grad(set_to_none=True)
            warm_loss, denom = torch.tensor(0.0, device=device), 0
            for j, pack in enumerate(caches_aux):
                if pack is None:
                    continue
                X, A, _R2, _Sp, _W = pack
                mu = policy(j, X)
                if warm_start_loss == "mse":
                    warm_loss = warm_loss + ((mu - A) ** 2).mean()
                else:
                    warm_loss = warm_loss + torch.abs(mu - A).mean()
                denom += 1
            warm_loss = warm_loss / max(1, denom)
            warm_loss.backward()
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            opt_pi.step()
            if verbose and (ep == 1 or ep == int(warm_start_epochs)):
                print(f"[fast3-warm {ep:03d}/{int(warm_start_epochs)}] imitation={float(warm_loss):.6f}")

    best_aux, wait_dc = float('inf'), 0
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
    best_pi_state = None
    for ep in range(1, epochs + 1):
        opt_pi.zero_grad(set_to_none=True)

        tot_win = torch.tensor(0.0, device=device)
        if float(lambda_win) != 0.0:
            for j, pack in enumerate(caches_win):
                if pack is None:
                    continue
                Xw, Aw, Wwin = pack
                mu_w = policy(j, Xw)
                bartlett_w = smooth_bartlett_loss(
                    action=Aw,
                    pred=mu_w,
                    phi=phi_n,
                    eta=eta,
                    rho_tail=rho_tail,
                    tau_abs=tau_abs,
                )
                P = prop_caches[j]
                if P is None:
                    P = 1.0
                tot_win += (Wwin * P * bartlett_w).sum()

        tot_aux = torch.tensor(0.0, device=device)
        for j, pack in enumerate(caches_aux):
            if pack is None:
                continue
            X, A, R2, Sp, W = pack
            mu = policy(j, X)
            bartlett = smooth_bartlett_loss(
                action=A,
                pred=mu,
                phi=phi_n,
                eta=eta,
                rho_tail=rho_tail,
                tau_abs=tau_abs,
            )
            r_shaped = _shaped_reward_weight(X, A, R2, Sp)
            P = prop_caches[j]
            if P is None:
                P = 1.0
            if verbose and ep == 1 and j == 0 and R2.numel() > 0:
                print(f"aux_reward={float(R2[0].item()):.3f}")
                print(f"aux_reward_shaped={float(r_shaped[0].item()):.3f}")

            tot_aux += (W * P * r_shaped * bartlett).sum()

        loss_pi = float(lambda_win) * tot_win + float(lambda_sh) * float(lambda_dc_aux) * tot_aux
        loss_pi.backward()
        grad_norm = _policy_grad_norm(policy.parameters()) if diag_enabled else None
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        opt_pi.step()

        cur_aux = float(loss_pi.detach().cpu())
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
            print(
                f"[fast3-pi {ep:03d}/{epochs}] "
                f"total={cur_aux:.6f} | window={float(tot_win):.6f} | shaped={float(tot_aux):.6f}"
            )

    if best_pi_state is not None:
        policy.load_state_dict(best_pi_state)

    return policy, qw_net


def pack_aux_rewards_for_dc(data, window_num, device,reward_choose="aux"):
    caches = []
    for j in range(window_num):
        Xs, As, Rs = [], [], []
        for pid in data.keys():
            if j >= len(data[pid]): 
                continue
            S  = np.asarray(data[pid][j]["state"],        dtype=float)  # (k,d)
            A  = np.asarray(data[pid][j]["drug_dosage"],  dtype=float)  # (k,)
            if reward_choose=="aux":
                R2 = np.asarray(data[pid][j]["reward2"],      dtype=float)  # (k,)
            else:
                R2 = np.asarray(data[pid][j]["reward"],      dtype=float)
            Xs.append(S); As.append(A); Rs.append(R2)
        if not Xs:
            caches.append(None)
            continue
        X  = torch.tensor(np.vstack(Xs),      dtype=torch.float32, device=device)
        A  = torch.tensor(np.concatenate(As), dtype=torch.float32, device=device)
        R2 = torch.tensor(np.concatenate(Rs), dtype=torch.float32, device=device)
        caches.append((X, A, R2))
    return caches


def train_dc_aux_only(
    data, 
    window_num=3,
    phi_n=0.01,
    hidden=(64,64), dmax=5.0, link='sigmoid',
    lr=1e-3, weight_decay=1e-4, epochs=200,
    device=None, verbose=False,
    max_grad_norm=None, print_every=10,
    beta_qmask=50.0,            # legacy, kept for backward-compatible calls
    lambda_distill=0.0,
    teacher_dict=None,
    patience=15, min_delta=1e-8,
    k_pi=1, reward_choose="aux", policy_init=None,
    train_val_ratio: float = 0.2,
    train_val_seed: int | None = None,
    eta=SMOOTH_BARTLETT_ETA,
    rho_tail=SMOOTH_BARTLETT_EPSILON,
    tau_abs=0.0,
    warm_start_epochs=0,
    warm_start_loss="l1",
):
    device = pick_device(device)
    del beta_qmask, train_val_ratio, train_val_seed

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

    if warm_start_epochs and int(warm_start_epochs) > 0:
        for ep in range(1, int(warm_start_epochs) + 1):
            opt_pi.zero_grad(set_to_none=True)
            warm_loss, denom = torch.tensor(0.0, device=device), 0
            for j, pack in enumerate(caches_aux):
                if pack is None:
                    continue
                X, A, _R, _W = pack
                mu = policy(j, X)
                if warm_start_loss == "mse":
                    warm_loss = warm_loss + ((mu - A) ** 2).mean()
                else:
                    warm_loss = warm_loss + torch.abs(mu - A).mean()
                denom += 1
            warm_loss = warm_loss / max(1, denom)
            warm_loss.backward()
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            opt_pi.step()
            if verbose and (ep == 1 or ep == int(warm_start_epochs)):
                print(f"[aux-warm {ep:03d}/{int(warm_start_epochs)}] imitation={float(warm_loss):.6f}")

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
                raise ValueError(
                    f"distill target shape mismatch at window {j}: {muj.shape[0]} vs {Xj.shape[0]}"
                )
            distill_cache[j] = (Xj_t, torch.tensor(muj, dtype=torch.float32, device=device))

    best, wait = float('inf'), 0
    diag_enabled = _smooth_diag_enabled()
    diag_every = _smooth_diag_every(print_every)
    if diag_enabled:
        _print_policy_diag(
            "aux_only" if reward_choose == "aux" else "full_step",
            0,
            None,
            None,
            _flat_cache_delta_stats(policy, caches_aux, phi_n),
        )

    best_state = None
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
                loss_term = smooth_bartlett_loss(
                    action=A_obs,
                    pred=mu,
                    phi=phi_n,
                    eta=eta,
                    rho_tail=rho_tail,
                    tau_abs=tau_abs,
                )
                tot  += (W * R2 * loss_term).sum()
            loss_main = tot

            loss_dist = torch.tensor(0.0, device=device)
            if distill_cache and lambda_distill != 0.0:
                chunk = []
                for j,(Xj_t, muj_t) in distill_cache.items():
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
                    "aux_only" if reward_choose == "aux" else "full_step",
                    ep,
                    cur,
                    grad_norm,
                    _flat_cache_delta_stats(policy, caches_aux, phi_n),
                )

            improved = (cur < best - min_delta)
            if improved:
                best, wait = cur, 0
                best_state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    if verbose:
                        print("[early-stop] freeze policy (aux-only)")
                    stop_training = True
                    break

        if verbose and (ep == 1 or ep == epochs or (ep % print_every == 0)):
            print(f"[ep {ep:03d}/{epochs}] auxDC={float(loss_main):.6f} "
                  f"| distill={float(loss_dist):.6f} "
                  f"| total={float(loss_pi):.6f}")
        if stop_training:
            break

    if best_state is not None:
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
        svr.fit(X, A, sample_weight=W)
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
    max_dc_iter=8, tol=1e-3, verbose=True,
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
