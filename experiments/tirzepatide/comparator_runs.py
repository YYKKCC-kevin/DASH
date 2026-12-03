#!/usr/bin/env python3
"""Comparators of the main analysis on the same partitions.  Called through run.py.

AUX-IDR, Grid-SOWL, Grid-SAL and Broadcast-Q (tuning.py), L-O and K-O (olearning.py) and behavior cloning
(behavior_cloning.py).  DASH-IDR, DWL-IDR and the original DWL-IDR are read from run A."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_runs as r26  # noqa: E402
import olearning as r19  # noqa: E402
import behavior_cloning as r23  # noqa: E402

r24, r22, r20, r18, r17, r13, r11, rcr, mms, trials = (r26.r24, r26.r22, r26.r20, r26.r18, r26.r17, r26.r13, r26.r11,
                                                        r26.rcr, r26.mms, r26.trials)
mm, torch = r26.mm, r26.torch
MASK, mask_for, restrict, RESTRICT = r26.MASK, r26.mask_for, r26.restrict, r26.RESTRICT
ARM = "fair"
R20_NAMES = {"Aux": "Aux", "Grid-SOWL": "Grid", "Grid-SAL": "SAL", "Broadcast-Q": "BQ"}   # R27 name -> r20 name
OLEARN = {"L-O": ("LO", "linear"), "K-O": ("KO", "rbf")}
LEARNERS = (*R20_NAMES, *OLEARN, "BC")
REF_A = HERE / "results_main" / "A"   # output of run A (--ref-a)
assert r19.r18 is r18 and r19.rcr is rcr and r23.r18 is r18


# ======================================================================================= AUX-IDR mask (23.2) =======
_ORIG = {}          # the unpatched pack, captured by install27 after the r11 / r17 installs


def _obs_rows(data, j):
    return [mask_for(pid, j, int(len(np.asarray(data[pid][j]["drug_dosage"])))) for pid in data
            if j < len(data[pid]) and int(len(np.asarray(data[pid][j]["drug_dosage"])))]


def pack_aux_r27(data, window_num, device, reward_choose="aux"):
    """The original pack (W = 1 / (n T_i), T_i over all decisions), then W = 0 on decisions without a BMI reward.
    Row order is the original one; reward2 must be finite so masked loss and gradient terms are exactly 0."""
    caches = _ORIG["pack"](data, window_num, device, reward_choose=reward_choose)
    assert reward_choose == "aux"
    out = []
    for j, pack in enumerate(caches):
        obs = _obs_rows(data, j)
        if pack is None:
            assert not obs
            out.append(None)
            continue
        X, A, R, W = pack
        o = torch.tensor(np.concatenate(obs), dtype=torch.bool, device=W.device)
        assert o.numel() == W.numel() == R.numel()
        assert bool(torch.isfinite(R).all()), "non-finite reward2 in the AUX pack"
        out.append((X, A, R, torch.where(o, W, torch.zeros_like(W))))
    return out


def install27():
    r26.install26()
    assert trials.train_dc_aux_only is mm.train_dc_aux_only and mm.train_dc_aux_only.__globals__ is mm.__dict__
    assert "pack" not in _ORIG and mm.pack_aux_rewards_for_patient_loss.__name__ == "pack_aux_rewards_for_patient_loss"
    _ORIG["pack"] = mm.pack_aux_rewards_for_patient_loss
    mm.pack_aux_rewards_for_patient_loss = pack_aux_r27


# ======================================================================================= learners ==================
def fit_r20(S, name, c, dicts=None):
    tr, va, te = dicts if dicts is not None else (S.sp["train"], S.sp["val"], S.sp["test"])
    return S.preds(r20.fit_candidate(R20_NAMES[name], c, ARM, S.seed, tr, va, te, S.log))


def tune_r20(S, name, tau=None, dicts=None):
    """R20 (14.4): every candidate fit on the training patients, V_val by FQE-gbm, first maximum in grid order."""
    cands = []
    for c in r20.candidates(R20_NAMES[name], ARM, tau):
        t0 = time.time()
        pred = fit_r20(S, name, c, dicts)
        pis = {part: r18.pik(pred[part]) for part in pred}
        fq = S.fqe(pis, kinds=("gbm",))["gbm"]
        cands.append(dict(params=c, V_val=fq["V_val"], V_test_diag=fq["V"],
                          mean_code_test=float((pis["test"] * r18.CODES).sum(1).mean()),
                          seconds=time.time() - t0, _pred=pred))
    best = max(range(len(cands)), key=lambda i: (cands[i]["V_val"], -i))
    return cands, best


def olearn_rows(S, train=None):
    train = S.sp["train"] if train is None else train
    Xtr, Ctr, Rtr, Ptr = r19.steps(train)
    Xva, Cva, Rva, _ = r19.steps(S.sp["val"])
    assert (Rtr > 0).all(), "shifted training rewards must be positive"
    return (Xtr, Ctr, Rtr, Ptr, Xva, Cva, Rva), r19.Prop(Xtr, Ctr)


def fit_olearn(S, kernel, rows, prop):
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        Xtr, Ctr, Rtr, Ptr, Xva, Cva, Rva = rows
        model, info = r19.olearn(kernel, Xtr, Ctr, Rtr, Ptr, prop, Xva, Cva, Rva)
    info["svr_convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    info["seconds"] = time.time() - t0
    return S.preds({part: r19.predict(model, S.sp[part]) for part in ("train", "val", "test")}), info


def predict_bc(model, d):
    """behavior_cloning.run_one.predict: the most probable code (0-5) at each step."""
    return {pid: [np.argmax(r23.proba6(model, np.asarray(w["state"], float)[:len(np.asarray(w["drug_dosage"]).ravel())]), 1)
                  .astype(float) for w in ws] for pid, ws in d.items()}


def fit_bc(S, train=None):
    train = S.sp["train"] if train is None else train
    Xtr, Ctr, _, _ = r19.steps(train)
    Xva, Cva, _, _ = r19.steps(S.sp["val"])
    res = {}
    for name, grid in r23.GRIDS.items():
        cand = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for hp in grid:
                m = r23.make(name, hp).fit(Xtr, Ctr)
                ll = float(-np.mean(np.log(r23.proba6(m, Xva)[np.arange(len(Cva)), Cva])))
                cand.append((ll, hp, m))
        ll, hp, m = min(cand, key=lambda z: z[0])
        res[name] = dict(hp=hp, val_logloss=ll, grid=[{"hp": c[1], "val_logloss": c[0]} for c in cand],
                         _pred=S.preds({part: predict_bc(m, S.sp[part]) for part in ("train", "val", "test")}))
    return res, min(res, key=lambda k: res[k]["val_logloss"])


def finish(S, pred, extra, restricted=True):
    pis = {part: r18.pik(pred[part]) for part in pred}
    L = {**extra, "mean_code_test": float((pis["test"] * r18.CODES).sum(1).mean()), "rare": S.rare(pis["test"]),
         **S.fqe(pis)}
    if restricted:
        L["restricted"] = S.restricted(pred)
    return L


def strip(cands):
    return [{k: v for k, v in x.items() if not k.startswith("_")} for x in cands]


# ======================================================================================= one split =================
def run_split(raw, seed, log, refA):
    tic = time.time()
    S = r26.Split(raw, ARM, seed, log)
    assert S.table_hash == refA["table_hash"], "C21: step table differs from R26 run A"
    out = {"seed": seed, "arm": ARM, "mask_mode": "mask", "table_hash": S.table_hash, "C21_same_table_as_A": True,
           "c18_state_max_abs_diff": S.c18_state_diff, "effective_aux_weight": S.eff_aux_weight(), "learners": {}}
    L = out["learners"]
    tau = None
    for name in R20_NAMES:
        t0 = time.time()
        cands, best = tune_r20(S, name, tau)
        sel = cands[best]
        if name == "Grid-SOWL":
            tau = sel["params"]["tau"]
        L[name] = finish(S, sel["_pred"], {"selected": sel["params"], "selected_index": best,
                                           "n_candidates": len(cands), "grid": strip(cands)})
        L[name]["seconds"] = time.time() - t0
        log_line(seed, name, L[name])
    rows, prop = olearn_rows(S)
    for name, (_, kernel) in OLEARN.items():
        pred, info = fit_olearn(S, kernel, rows, prop)
        L[name] = finish(S, pred, {"selected": info["selected"], "olearn": info})
        log_line(seed, name, L[name])
    res, pick = fit_bc(S)
    cand = {k: {"hp": v["hp"], "val_logloss": v["val_logloss"], "grid": v["grid"],
                **S.fqe({part: r18.pik(v["_pred"][part]) for part in v["_pred"]})} for k, v in res.items()}
    L["BC"] = finish(S, res[pick]["_pred"], {"selected": {"learner": pick, **res[pick]["hp"]}, "candidates": cand})
    log_line(seed, "BC", L["BC"])
    for name, Lx in L.items():
        for c, R in Lx["restricted"].items():
            assert set(R) >= {"gbm", "lin", "mass_moved_test", "fallback_share_test"}
    out["seconds"] = time.time() - tic
    return out


def log_line(seed, name, L):
    print(f"  R27 {seed} {name} selected {L['selected']} V_test gbm {L['gbm']['V']:.3f} lin {L['lin']['V']:.3f} | "
          f"c.05 {L['restricted']['0.05']['gbm']['V']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["main"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(40, 70)))
    ap.add_argument("--out-root", default=str(HERE / "results_main" / "r27"))
    ap.add_argument("--log", default=os.devnull)
    ap.add_argument("--ref-a", default=str(REF_A))
    a = ap.parse_args()
    assert set(a.seeds) <= set(range(40, 70))
    ref_a = Path(a.ref_a)
    rcr.torch.set_num_threads(1)
    rcr.torch.set_num_interop_threads(1)
    r11.install()
    r17.install17()
    mms._pack_shared_grid_classifier_rows = r20.pack_rows_r20
    install27()
    cohorts, info = r26.build_cohorts()
    code = {p.name: r20.sha(p) for p in [Path(__file__), HERE / "main_runs.py", HERE / "component_ablation.py",
                                         HERE / "tuning.py", HERE / "olearning.py", HERE / "behavior_cloning.py",
                                         HERE / "fqe.py", HERE / "protocol_shared_reward.py"]}
    out = Path(a.out_root)
    with open(a.log, "a") as log:
        raw = cohorts["F"]
        m = r26.obs_mask(raw)
        MASK.clear()
        MASK.update(m)
        out.mkdir(parents=True, exist_ok=True)
        for seed in a.seeds:
            dest = out / f"fair_{seed}.json"
            if dest.exists():
                continue
            refA = json.loads((ref_a / f"{ARM}_{seed}.json").read_text())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = run_split(raw, seed, log, refA)
            r.update(code=code, cohort="F", cohort_counts=r26.counts(raw, m))
            dest.write_text(json.dumps(r, indent=1, default=float))
            print(f"R27 fair {seed} | " + " ".join(f"{n} {L['gbm']['V']:.3f}" for n, L in r["learners"].items())
                  + f" | effW {r['effective_aux_weight']:.3f} | {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
