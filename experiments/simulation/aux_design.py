"""Auxiliary-reward designs.  patch(mm, mode) replaces modeling_methods.idr for the auxiliary draws.

mode "mix2" (the Linear setting of the paper): the centre of the auxiliary reward is the optimal dose plus delta(x) with
probability ((1 - rho) / 0.8)**2 and plus U(-b, b), b = 0.3 / rho, otherwise.  No extra random number is drawn.
mode "sys" (delta(x) at every step) and mode "mix" (probability (1 - rho) / 0.8) are variants not used in the paper."""
import numpy as np


def irwin_hall3_cdf(z):
    """CDF of X1 + X2 + X3, Xi iid U(-1, 1)."""
    y = np.clip((np.asarray(z, float) + 3.0) / 2.0, 0.0, 3.0)      # sum of three U(0, 1)
    return np.where(y < 1, y ** 3 / 6, np.where(y < 2, (-2 * y ** 3 + 9 * y ** 2 - 9 * y + 3) / 6, 1 - (3 - y) ** 3 / 6))


def delta(X, overlap):
    X = np.asarray(X, float)
    return (0.3 / overlap) * (2.0 * float(irwin_hall3_cdf(X[2] + X[6] + X[7])) - 1.0)


def mix_weight(overlap):
    """share of systematic aux steps, 0 at rho = 1 and 1 at rho = .2."""
    w = (1.0 - float(overlap)) / 0.8
    return 0.0 if w <= 1e-9 else (1.0 if w >= 1.0 - 1e-9 else w)


def mix2_weight(overlap):
    """share of systematic aux steps, ((1 - rho)/0.8)**2; 0 at rho = 1 and 1 at rho = .2."""
    return mix_weight(overlap) ** 2


def patch(mm, mode="sys"):
    assert mode in ("sys", "mix", "mix2"), mode
    orig = mm.idr
    mm._aux_mix_count = [0, 0]                                   # [aux draws, systematic draws]

    def idr(X, aux=True, test=False, overlap=1, linear=False, rng=None):
        if aux and not test:
            rng = np.random.default_rng() if rng is None else rng
            base = orig(X, aux=False, test=True, overlap=overlap, linear=linear)   # noise-free d*, no RNG use
            u = rng.uniform(-0.3 / overlap, 0.3 / overlap)                          # the original draw (keeps the stream)
            if mode == "sys":
                return base + delta(X, overlap)
            w = mix_weight(overlap) if mode == "mix" else mix2_weight(overlap)
            mm._aux_mix_count[0] += 1
            if w == 0.0:
                return base + u                                   # identical to the original idr
            if w == 1.0:
                mm._aux_mix_count[1] += 1
                return base + delta(X, overlap)                   # mode "sys"
            b = 0.3 / overlap
            v = (u + b) / (2.0 * b)
            if v < w:
                mm._aux_mix_count[1] += 1
                return base + delta(X, overlap)
            return base + (-b + 2.0 * b * (v - w) / (1.0 - w))    # U(-b, b) again, independent of the choice
        return orig(X, aux=aux, test=test, overlap=overlap, linear=linear, rng=rng)
    mm.idr = idr
    mm._aux_shift = mode
    return mm
