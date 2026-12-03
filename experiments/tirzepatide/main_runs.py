#!/usr/bin/env python3
"""Main analysis and sensitivity analyses S1 and S2, 30 patient-level partitions (seeds 40-69).  Called through run.py.

Run A   935 decisions; V1, V2, V3, V4 (component_ablation.py) and DWL, the original unweighted DWL-IDR
Run S1  same-day decisions collapsed (913 decisions); V1, V2, V3, DWL
Run S2  missing BMI rewards filled with the training median; V2, V3, V4
Decisions without a BMI reward stay in their windows and get zero weight in the auxiliary term (run A and S1).  Policies
are also evaluated after restriction to dose levels with estimated behavior probability at least .05 or .10.
Only split-level aggregates are written."""
import argparse
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import component_ablation as r24  # noqa: E402

r22, rcr, r18, r17, r13, r11, mms, r20, trials = r24.r22, r24.rcr, r24.r18, r24.r17, r24.r13, r24.r11, r24.mms, r24.r20, r24.trials
cp, mm, torch = r11.cp, r11.mm, rcr.torch
import reward_shaping_bootstrap_bagging_search as rsbbs  # noqa: E402  (same module objects the learners use)
import run_real_data_analysis as rda  # noqa: E402

PHIS, SCALES, BOOT = r24.PHIS, r24.SCALES, r20.BOOT
RESTRICT = (.05, .10)
DAYS = 18                                  # raw state column s3_days_since_first (r17_state.json)
FILL = r17.FILL                            # raw state columns S4-S6, median-filled per split
N_CONT = r17.N_CONT
IDX = ["patient_id", "window_id", "step_id"]
RUNS = {"A": ("F", "mask", ("V1", "V2", "V3", "V4", "DWL")),
        "S1": ("F1d", "mask", ("V1", "V2", "V3", "DWL")),
        "S2": ("F", "fill", ("V2", "V3", "V4"))}
RESTRICTED_RUNS = ("A", "S1")


# ======================================================================================= missing-BMI mask ==========
MASK = {}          # str(patient id) -> [bool array per window]; True = the decision has a BMI reward
LOG = {"calibrator": [], "v4": []}


def obs_mask(raw):
    return {str(pid): [np.isfinite(cp.auxiliary_matrix(w)).any(axis=1) for w in ws] for pid, ws in raw.items()}


def mask_for(pid, j, n):
    o = MASK[str(pid).split("__boot")[0]][j]
    assert len(o) == n, (pid, j, len(o), n)
    return o


def fit_calibrator_masked(train_dict, ridge_alpha=1.0):
    """rda.fit_primary_calibrated_aux_reward_dict with reward2 restricted to observed decisions."""
    rows = []
    for pid, windows in train_dict.items():
        for j, w in enumerate(windows):
            r2 = np.asarray(w.get("reward2", []), dtype=float)
            r2 = r2[mask_for(pid, j, len(r2)) & np.isfinite(r2)]
            if r2.size:
                rows.append((float(np.mean(r2)), float(w.get("value_diff", np.nan))))
    assert len(rows) >= 2
    X, y = np.asarray([[r[0]] for r in rows]), np.asarray([r[1] for r in rows])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    scaler = rda.StandardScaler()
    ridge = rda.Ridge(alpha=float(ridge_alpha))
    ridge.fit(scaler.fit_transform(X), y)
    step = []
    for pid, windows in train_dict.items():
        for j, w in enumerate(windows):
            r2 = np.asarray(w.get("reward2", []), dtype=float)
            r2 = r2[mask_for(pid, j, len(r2))]
            if r2.size:
                step.extend(ridge.predict(scaler.transform(r2.reshape(-1, 1))).tolist())
    step = np.asarray(step, dtype=float)
    step = step[np.isfinite(step)]
    transform = {"mu": float(np.mean(step)), "sd": float(np.std(step) + 1e-8)}
    return {"scaler": scaler, "ridge": ridge, "transform": transform, "ridge_alpha": float(ridge_alpha),
            "coef": float(ridge.coef_[0]) if np.ndim(ridge.coef_) > 0 else float(ridge.coef_),
            "intercept": float(ridge.intercept_), "n_train_windows": int(X.shape[0]),
            "train_raw_mean": transform["mu"], "train_raw_sd": transform["sd"], "n_train_steps": int(step.size)}


def prepare_aux_r26(train_dict, method, aux_reward_type="simple_average", ridge_alpha=1.0, temperature=1.0):
    assert method == "rewards_2waynew" and aux_reward_type == "primary_calibrated"
    cal = fit_calibrator_masked(train_dict, ridge_alpha=ridge_alpha)
    LOG["calibrator"].append({k: cal[k] for k in ("coef", "intercept", "n_train_windows", "n_train_steps",
                                                    "train_raw_mean", "train_raw_sd")})
    out = rda.apply_primary_calibrated_aux_reward_dict(train_dict, cal, temperature=temperature)
    return out, {"aux_reward_type": aux_reward_type, "aux_calibration_used": True,
                 "aux_calibration_n_train_windows": cal["n_train_windows"],
                 "aux_calibration_coef": cal["coef"], "aux_calibration_intercept": cal["intercept"]}


_pack_orig = mm.pack_aux_rewards_for_dc_with_next_patient_loss


def pack_r26(data, window_num, device):
    """The original pack, then W = 0 on decisions without a BMI reward (same row order as the original)."""
    caches = _pack_orig(data, window_num, device)
    out = []
    for j, pack in enumerate(caches):
        obs = [mask_for(pid, j, len(data[pid][j]["drug_dosage"])) for pid in data
               if j < len(data[pid]) and len(data[pid][j]["drug_dosage"])]
        if pack is None:
            assert not obs
            out.append(None)
            continue
        o = torch.tensor(np.concatenate(obs), dtype=torch.bool, device=pack[4].device)
        assert o.numel() == pack[4].numel()
        X, A, R2, Sp, W = pack
        out.append((X, A, R2, Sp, torch.where(o, W, torch.zeros_like(W))))
    return out


def _compile_fast3_r26():
    src = inspect.getsource(mm.train_dc_with_aux_fast3)
    subs = [("def train_dc_with_aux_fast3(\n", "def train_dc_with_aux_fast3_r26(\n"),
            ("            aux_chunks.append(R2.detach().reshape(-1))\n",
             "            aux_chunks.append(R2.detach().reshape(-1)[_W.reshape(-1) > 0])\n"),
            ("            adv_chunks.append(advantage.detach().reshape(-1))\n",
             "            adv_chunks.append(advantage.detach().reshape(-1)[_W.reshape(-1) > 0])\n")]
    for a, b in subs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    ns = {}
    exec(compile(src, mm.__file__ + "::train_dc_with_aux_fast3_r26", "exec"), mm.__dict__, ns)
    fn = ns["train_dc_with_aux_fast3_r26"]
    assert fn.__globals__ is mm.__dict__
    return fn


_auxtarget_orig = r24.train_reward_model_auxtarget


def train_reward_model_aux_r26(data, *args, **kw):
    """V4: the R24 BMI-target reward net, fitted on the windows in which every decision has a BMI reward."""
    keep = {}
    for pid, ws in data.items():
        k = [w for j, w in enumerate(ws) if mask_for(pid, j, len(w["drug_dosage"])).all()]
        if k:
            keep[pid] = k
    LOG["v4"].append({"windows": sum(map(len, keep.values())), "windows_all": sum(map(len, data.values())),
                      "decisions": sum(len(w["drug_dosage"]) for ws in keep.values() for w in ws)})
    return _auxtarget_orig(keep, *args, **kw)


def install26():
    rsbbs.prepare_aux_reward_for_method = prepare_aux_r26
    mm.pack_aux_rewards_for_dc_with_next_patient_loss = pack_r26
    rsbbs.train_dc_with_aux_fast3 = _compile_fast3_r26()
    r24.train_reward_model_auxtarget = train_reward_model_aux_r26   # r24.fit_variant looks this name up at call time


# ======================================================================================= cohorts ===================
def collapse_same_day(raw):
    """F-1d (22.2): in each consecutive same-day pair keep the later record in stored order."""
    out, n = {}, 0
    for pid, ws in raw.items():
        out[pid] = []
        for w in ws:
            S = np.asarray(w["state"], float)
            drop = np.zeros(len(S), bool)
            drop[:-1] = S[1:, DAYS] == S[:-1, DAYS]
            if not drop.any():
                out[pid].append(w)
                continue
            t = np.flatnonzero(drop)
            assert np.array_equal(S[t], S[t + 1], equal_nan=True), "same-day pair with different states"
            keep = np.flatnonzero(~drop)
            new = dict(w)
            for k, v in w.items():
                if k != "value_diff":
                    assert len(v) == len(S), k
                    new[k] = [v[i] for i in keep]
            out[pid].append(new)
            n += int(drop.sum())
    return out, n


def build_cohorts():
    F, info_f = r13.build("G5")
    G6, info_g6 = r13.build("G6")
    F1d, n_coll = collapse_same_day(F)
    return {"F": F, "G6": G6, "F1d": F1d}, {"F": info_f, "G6": info_g6,
                                            "F1d": {"from": "F", "same_day_records_dropped": n_coll}}


def counts(raw, mask):
    o = np.concatenate([x for ws in mask.values() for x in ws])
    win_full = sum(int(x.all()) for ws in mask.values() for x in ws)
    win_none = sum(int(not x.any()) for ws in mask.values() for x in ws)
    win_part = sum(int(x.any() and not x.all()) for ws in mask.values() for x in ws)
    part_missing = sum(int((~x).sum()) for ws in mask.values() for x in ws if x.any() and not x.all())
    return {"patients": len(raw), "windows": sum(map(len, raw.values())), "decisions": int(o.size),
            "decisions_with_bmi": int(o.sum()), "windows_all_bmi": win_full, "windows_no_bmi": win_none,
            "windows_partial_bmi": win_part, "decisions_missing_in_partial_windows": part_missing}


# ======================================================================================= dose-support restriction ===
def restrict(pred, phat, c):
    """pi_c (22.4): pi_K on codes with phat >= c, renormalized; fallback = supported code nearest clip(pred),
    ties to the larger phat.  Returns (pi_c, mass moved per decision, fallback flag)."""
    piK = r18.pik(np.asarray(pred, float))
    sup = phat >= c
    assert sup.any(axis=1).all(), "empty supported set"
    num = piK * sup
    s = num.sum(1)
    out = np.zeros_like(num)
    ok = s > 0
    out[ok] = num[ok] / s[ok, None]
    p = np.clip(pred, 0, 5)
    for i in np.flatnonzero(~ok):
        cand = np.flatnonzero(sup[i])
        best = cand[np.lexsort((-phat[i, cand], np.abs(r18.CODES[cand] - p[i])))[0]]
        out[i, best] = 1.
    return out, (piK * ~sup).sum(1), ~ok


# ======================================================================================= one split =================
def prepare(raw, arm, seed):
    rcr.set_arm(arm)
    parts_raw = rcr.split_train_val_test_by_patient(raw, seed=seed)[:3]
    train_raw, val_raw, test_raw = parts_raw
    params = rcr.fit_preprocessor(train_raw)
    train, val, test = [rcr.convert_data_format(rcr.transform_data(part, params)) for part in parts_raw]
    train, held, _ = rcr.encode_categories(train, {**val, **test})
    val, test = ({p: held[p] for p in val}, {p: held[p] for p in test})
    train, val, test, _ = rcr.standardize_train_val_test_from_train(train, val, test)
    rcr.assert_no_patient_leakage(train, val, test)
    EVAL = {"train": deepcopy(train), "val": deepcopy(val), "test": deepcopy(test)}
    for part, rawd in zip(("train", "val", "test"), parts_raw):
        for pid, ws in EVAL[part].items():
            for j, w in enumerate(ws):
                w["value_diff"] = float(rawd[pid][j]["value_diff"])
    return dict(raw=dict(zip(("train", "val", "test"), parts_raw)), params=params, train=train, val=val, test=test,
                EVAL=EVAL)


def c18_tables(sp, base, cols):
    """C18: the OPE step tables equal an independent rebuild from the raw cohort (keys, actions, terminal rewards,
    k, next-step links, states after fill / one-hot / z-score).  Returns max abs state diff and the table hash."""
    tr = np.vstack([np.asarray(w["state"], float) for ws in sp["raw"]["train"].values() for w in ws])
    med = {j: float(np.nanmedian(tr[:, j])) for j in FILL}

    def fill(S):
        S = np.asarray(S, float).copy()
        for j in FILL:
            S[:, j] = np.where(np.isfinite(S[:, j]), S[:, j], med[j])
        return S

    trf = fill(tr)
    cats = [np.unique(trf[:, j]) for j in range(3)]
    enc = lambda X: np.column_stack([*(X[:, j, None] == lv for j, lv in enumerate(cats)), X[:, 3:]]).astype(float)
    E = enc(trf)
    mu, sd = E[:, -N_CONT:].mean(0), E[:, -N_CONT:].std(0)
    sd = np.where(sd > 0, sd, 1.)
    worst, h = 0., hashlib.sha256()
    for part in ("train", "val", "test"):
        df, ep = base[part]
        keys, acts, rews, kk, X = [], [], [], [], []
        for pid, ws in sp["raw"][part].items():
            for j, w in enumerate(ws):
                n = len(w["state"])
                keys += [(str(pid), j, t) for t in range(n)]
                acts += [int(a) - 1 for a in w["drug_dosage"]]
                rews += [float(w["value_diff"])] * n
                kk += list(range(n - 1, -1, -1))
                X.append(fill(w["state"]))
        X = enc(np.vstack(X))
        X[:, -N_CONT:] = (X[:, -N_CONT:] - mu) / sd
        assert list(zip(df.patient_id, df.window_id, df.step_id)) == keys, f"C18 keys {part}"
        assert (df.action_code.to_numpy() == np.asarray(acts)).all(), f"C18 actions {part}"
        assert (df.primary_reward.to_numpy() == np.asarray(rews)).all(), f"C18 rewards {part}"
        assert (ep.k == np.asarray(kk)).all(), f"C18 k {part}"
        nb = np.flatnonzero(ep.k >= 1)
        assert (df.patient_id.to_numpy()[nb + 1] == df.patient_id.to_numpy()[nb]).all() and \
            (df.window_id.to_numpy()[nb + 1] == df.window_id.to_numpy()[nb]).all() and \
            (df.step_id.to_numpy()[nb + 1] == df.step_id.to_numpy()[nb] + 1).all(), f"C18 next-step links {part}"
        Z = df[cols].to_numpy(float)
        assert Z.shape == X.shape, (Z.shape, X.shape)
        worst = max(worst, float(np.abs(Z - X).max()))
        for a in (df[IDX[1:]].to_numpy(np.int64), df.patient_id.to_numpy(str), df.action_code.to_numpy(np.int64),
                  df.primary_reward.to_numpy(float), Z):
            h.update(np.ascontiguousarray(a).tobytes())
    assert worst < 1e-9, f"C18 states {worst}"
    return worst, h.hexdigest()


class Split:
    """Preprocessing, behaviour model, OPE step tables and FQE helpers for one (cohort, seed); as r24.run_one."""

    def __init__(self, raw, arm, seed, log):
        self.arm, self.seed, self.log = arm, seed, log
        sp = self.sp = prepare(raw, arm, seed)
        train_df = rcr.build_ope_step_dataframe(sp["train"])
        cols = self.cols = rcr.infer_state_feature_cols(train_df)
        assert np.isfinite(train_df[cols + ["primary_reward"]].to_numpy()).all()
        self.behavior = rcr.fit_behavior_dose_model(train_df, cols)
        self.base = {}
        for part, evald in sp["EVAL"].items():
            df = rcr.build_ope_step_dataframe(evald)
            assert list(rcr.infer_state_feature_cols(df)) == cols
            self.base[part] = (df, r18.Ep(df, cols))
        self.ep = {part: self.base[part][1] for part in self.base}
        self.phat = {part: self.beh(self.base[part][0]) for part in self.base}
        self.c18_state_diff, self.table_hash = c18_tables(sp, self.base, cols)

    def beh(self, df):
        P = self.behavior.predict_proba(df[self.cols].to_numpy())
        o = np.zeros((len(df), 6))
        o[:, self.behavior.named_steps["clf"].classes_.astype(int)] = P
        return o

    def preds(self, p):
        out = {}
        for part, evald in self.sp["EVAL"].items():
            df = rcr.build_ope_step_dataframe(evald, predictions_by_method={"x": p[part]})
            assert (df[IDX].to_numpy() == self.base[part][0][IDX].to_numpy()).all()
            out[part] = df["pred_x"].to_numpy(float)
        return out

    def fit(self, name, c, train=None):
        train = self.sp["train"] if train is None else train
        sp = self.sp
        if name == "DWL":
            p = r22.fit_candidate("DWL", dict(phi=c["phi"], b=c["b"]), self.arm, self.seed, train, sp["val"],
                                  sp["test"], self.log)
        else:
            p = r24.fit_variant("DASH" if name == "V3" else name, c, self.arm, self.seed, train, sp["val"], sp["test"],
                                self.log)
        return self.preds(p)

    def fqe(self, pis, kinds=r18.QKINDS):
        out = {}
        for kind in kinds:
            m = r18.fqe_fit(kind, self.ep["train"], self.ep["train"].z, pis["train"])
            te, va = r18.td_terms(m, kind, self.ep["test"], pis["test"]), r18.td_terms(m, kind, self.ep["val"], pis["val"])
            out[kind] = {"V": te["V"], "V_val": va["V"], "td_test": te["td"], "factual_test": te["factual"]}
        return out

    def rare(self, pi_test):
        return {f"{c:.2f}": float((pi_test * (self.phat["test"] < c)).sum(1).mean()) for c in RESTRICT}

    def restricted(self, pred):
        out = {}
        for c in RESTRICT:
            R = {part: restrict(pred[part], self.phat[part], c) for part in pred}
            out[f"{c:.2f}"] = {**self.fqe({part: R[part][0] for part in R}),
                               "mass_moved_test": float(R["test"][1].mean()),
                               "fallback_share_test": float(R["test"][2].mean()),
                               "mass_moved_train": float(R["train"][1].mean())}
        return out

    def eff_aux_weight(self):
        """22.2: sum of W over unmasked / all training decisions (W = 1 / (n_patients * steps of the patient))."""
        tr = self.sp["train"]
        share = [np.concatenate([mask_for(pid, j, len(w["drug_dosage"])) for j, w in enumerate(ws)]).mean()
                 for pid, ws in tr.items()]
        return float(np.mean(share))

    def v4_eligible(self):
        tr = self.sp["train"]
        el = [(pid, j) for pid, ws in tr.items() for j, w in enumerate(ws) if mask_for(pid, j, len(w["drug_dosage"])).all()]
        return {"windows": len(el), "windows_all": sum(map(len, tr.values())),
                "decisions": sum(len(tr[pid][j]["drug_dosage"]) for pid, j in el)}


def candidates(name):
    if name == "DWL":
        return [dict(phi=p, b=b) for b in BOOT for p in PHIS]                         # 28, R22b order
    return [dict(phi=p, s=x, b=b) for b in BOOT for p in PHIS for x in SCALES]       # 224, R24 order


def run_split(raw, run, seed, log):
    tic = time.time()
    _, mode, learners = RUNS[run]
    S = Split(raw, "fair", seed, log)
    out = {"run": run, "seed": seed, "arm": "fair", "mask_mode": mode, "table_hash": S.table_hash,
           "c18_state_max_abs_diff": S.c18_state_diff, "effective_aux_weight": S.eff_aux_weight(),
           "v4_eligible_train": S.v4_eligible(), "learners": {}}
    phat_test, lv = S.phat["test"], S.ep["test"].lv
    out["rare_reference"] = {"behaviour_policy": S.rare(phat_test),
                             "logged": {f"{c:.2f}": float((phat_test[np.arange(len(lv)), lv] < c).mean()) for c in RESTRICT}}
    for name in learners:
        LOG["calibrator"].clear()
        LOG["v4"].clear()
        cands = []
        for c in candidates(name):
            t0 = time.time()
            pred = S.fit(name, c)
            pis = {part: r18.pik(pred[part]) for part in pred}
            fq = S.fqe(pis, kinds=("gbm",))["gbm"]
            cands.append(dict(params=c, V_val=fq["V_val"], V_test_diag=fq["V"],
                              mean_code_test=float((pis["test"] * r18.CODES).sum(1).mean()),
                              seconds=time.time() - t0, _pred=pred))
        best = max(range(len(cands)), key=lambda i: (cands[i]["V_val"], -i))   # first maximum in grid order
        sel = cands[best]
        pis = {part: r18.pik(sel["_pred"][part]) for part in sel["_pred"]}
        L = {"selected": sel["params"], "selected_index": best, "mean_code_test": sel["mean_code_test"],
             "rare": S.rare(pis["test"]), **S.fqe(pis),
             "grid": [{k: v for k, v in x.items() if not k.startswith("_")} for x in cands]}
        if run in RESTRICTED_RUNS:
            L["restricted"] = S.restricted(sel["_pred"])
        if name != "DWL" and name != "V1":
            cal = {json.dumps(x, sort_keys=True) for x in LOG["calibrator"]}
            assert len(cal) == 1, "calibrator should not depend on the candidate"
            L["calibrator"] = json.loads(cal.pop())
        if name == "V4":
            L["v4_reward_net"] = sorted({json.dumps(x, sort_keys=True) for x in LOG["v4"]})
        out["learners"][name] = L
        print(f"  {run} {seed} {name} selected {sel['params']} V_val {sel['V_val']:.3f} V_test {L['gbm']['V']:.3f}"
              + (f" | c.05 {L['restricted']['0.05']['gbm']['V']:.3f}" if "restricted" in L else "")
              + f" {sum(x['seconds'] for x in cands):.0f}s", flush=True)
    out["seconds"] = time.time() - tic
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=list(RUNS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(40, 70)))
    ap.add_argument("--out-root", default=str(HERE / "results_main"))
    ap.add_argument("--log", default=os.devnull)
    a = ap.parse_args()
    assert set(a.seeds) <= set(range(40, 70))
    rcr.torch.set_num_threads(1)
    rcr.torch.set_num_interop_threads(1)
    r11.install()
    r17.install17()
    mms._pack_shared_grid_classifier_rows = r20.pack_rows_r20
    install26()
    cohorts, info = build_cohorts()
    code = {p.name: r20.sha(p) for p in [Path(__file__), HERE / "component_ablation.py", HERE / "tuning_wide.py",
                                         HERE / "tuning.py", HERE / "fqe.py", HERE / "protocol_shared_reward.py"]}
    out = Path(a.out_root)
    with open(a.log, "a") as log:
        coh, mode, _ = RUNS[a.run]
        raw = cohorts[coh]
        m = obs_mask(raw)
        MASK.clear()
        MASK.update(m if mode == "mask" else {p: [np.ones(len(x), bool) for x in ws] for p, ws in m.items()})
        dest_dir = out / a.run
        dest_dir.mkdir(parents=True, exist_ok=True)
        for seed in a.seeds:
            dest = dest_dir / f"fair_{seed}.json"
            if dest.exists():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = run_split(raw, a.run, seed, log)
            if a.run == "S2" and (out / "A" / f"fair_{seed}.json").exists():
                r["C18_same_table_as_A"] = json.loads((out / "A" / f"fair_{seed}.json").read_text())["table_hash"] == r["table_hash"]
                assert r["C18_same_table_as_A"], "C18: run S2 step table differs from run A"
            r.update(code=code, cohort=coh, cohort_info=info.get(coh),
                     cohort_counts=counts(raw, m))
            dest.write_text(json.dumps(r, indent=1, default=float))
            print(f"{a.run} fair {seed} | " + " ".join(f"{n} {L['gbm']['V']:.3f}" for n, L in r["learners"].items())
                  + f" | effW {r['effective_aux_weight']:.3f} | {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
