#!/usr/bin/env python3
"""Choice of the auxiliary channel and of its handling; extends protocol_validation.py.

Cell "G5" (BMI reward, interpolated, every decision kept) is the one used in the paper."""
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_validation as r12  # noqa: E402

r11, rre, rcr, cp = r12.r11, r12.rre, r12.rcr, r12.cp
ALL5 = ("reward_bmi", "reward_cho", "reward_choldl", "reward_chononhdl", "reward_chohdl")
CH = json.loads((HERE / "data_manifest.json").read_text())["aux_input"]
SOURCES = {"OBS": (rre.DATA, rre.DATA_SHA), "INT": (rre.REPO / CH["input"], CH["input_sha256"])}
CELLS = {  # name: (source, channels, orient, drop)
    "G1": ("OBS", ALL5, False, False), "G2": ("OBS", ALL5, False, True),
    "G3": ("OBS", ("reward_bmi",), False, False), "G4": ("OBS", ALL5, True, False),
    "G5": ("INT", ("reward_bmi",), False, False), "G6": ("INT", ("reward_bmi",), False, True),
    "G7": ("INT", ALL5, False, False), "G8": ("INT", ALL5, True, False),
    "G9": ("INT", ("reward_bmi", "reward_chononhdl"), False, False), "G10": ("INT", ALL5, True, True),
    "G6P": ("INT", ("reward_bmi",), False, True),  # control: G6 with the BMI step rewards permuted
}
PERMUTE = {"G6P": 20261110}  # cell -> RNG seed
ABLATIONS = {"noadv": (True, False), "noaux": (False, True), "const": (True, True)}  # (zero adv, zero reward2)


def permute_channels(cohort, keys, seed):
    """Shuffle each channel's finite step values across all steps of the cohort; NaN positions stay NaN."""
    rng = np.random.default_rng(seed)
    out = {p: [{**w, **{k: list(map(float, w[k])) for k in keys}} for w in ws] for p, ws in cohort.items()}
    for k in keys:
        slots = [(w, i) for ws in out.values() for w in ws for i, v in enumerate(w[k]) if np.isfinite(v)]
        values = rng.permutation([w[k][i] for w, i in slots])
        for (w, i), v in zip(slots, values):
            w[k][i] = float(v)
    return out


def window_link(cohort, key):
    """Spearman(value_diff, window sum of the channel) over windows where it is finite throughout."""
    pairs = [(w["value_diff"], float(np.sum(w[key]))) for ws in cohort.values() for w in ws
             if len(w[key]) and np.isfinite(np.asarray(w[key], float)).all()]
    return (float(spearmanr(*zip(*pairs)).statistic) if len(pairs) > 2 else float("nan")), len(pairs)


def build(cell):
    source, keys, orient, drop = CELLS[cell]
    path, digest = SOURCES[source]
    assert rcr.sha(path) == digest, "Unexpected clinical input; do not unpickle"
    raw_all = pickle.loads(path.read_bytes())
    cp.AUX_KEYS = tuple(keys)  # auxiliary_matrix / retained_cohort / aligned_cohort_r10 read this at call time
    raw, audit = rre.aligned_cohort_r10(cp.retained_cohort(raw_all))
    permuted = cell in PERMUTE
    if permuted:
        raw = permute_channels(raw, keys, PERMUTE[cell])
    links, flipped = {k: window_link(raw, k) for k in keys}, []
    if orient:
        flipped = [k for k in keys if links[k][0] < 0]
        raw = {p: [{**w, **{k: [-float(v) for v in w[k]] for k in flipped}} for w in ws] for p, ws in raw.items()}
    drop_audit = None
    if drop:
        raw, drop_audit = r11.drop_no_aux_steps(raw)
    return raw, {"source": source, "input_sha256": digest, "aux_keys": list(keys), "orient": orient,
                 "permuted_seed": PERMUTE.get(cell),
                 "window_links": links, "flipped": flipped, "drop_no_aux_steps": drop,
                 "alignment_audit": audit, "drop_audit": drop_audit}
