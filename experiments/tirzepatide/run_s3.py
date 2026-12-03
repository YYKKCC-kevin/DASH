#!/usr/bin/env python3
"""Sensitivity analysis S3 (pre-dose timing) on the patients and partitions of run A.

python run_s3.py --seeds 40 46 52 --out-root results_s3      -> results_s3/S3b/fair_<seed>.json
State values recorded on the decision day with unknown order are rebuilt from earlier days, and windows whose opening
HbA1c is dated on their first decision day are excluded.  --check-only builds the cohort and partitions without fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol_state22 as r17  # noqa: E402
import step_index as r29m  # noqa: E402

PROTECTED = [HERE / "results_main"]
LEARNERS = ("V1", "V2", "V3", "V4", "DWL")
VITALS = {"HR": 12, "SBP": 13, "DBP": 14}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(40, 70)))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--log", default="/dev/null")
    ap.add_argument("--check-only", action="store_true", help="C29: build the cohorts and partitions without fitting")
    a = ap.parse_args()
    out = Path(a.out_root).resolve()
    for p in PROTECTED:
        assert not (out == p.resolve() or p.resolve() in out.parents), f"refusing old output directory {p}"
    man = json.loads((HERE / "data_manifest.json").read_text())
    st29 = man["analysis"]
    path, digest = r17.rre.REPO / man["s3"]["output"], man["s3"]["output_sha256"]
    s3w = json.loads((r17.rre.REPO / man["s3"]["windows"]).read_text())
    excl = s3w["first_steps"]                                 # first decisions of the excluded windows (stored order)
    vit_fill = [VITALS[k] for k in s3w["vitals_newly_missing"]]
    seeds, root = a.seeds, out
    assert sha(path) == digest, f"unexpected input {path}"
    r17.DATA17, r17.DATA17_SHA = path, digest
    for c in vit_fill:                                        # 26.1: a vital left missing joins the per-split fill
        if c not in r17.FILL:
            r17.FILL.append(c)
    orig_build, calls = r17.r13.build, []

    def build_checked(cell, *args, **kw):                     # as run (C22b)
        src = r17.r13.SOURCES["INT"]
        assert (Path(src[0]), src[1]) == (path, digest), f"INT source {src} is not the chosen input"
        calls.append(cell)
        return orig_build(cell, *args, **kw)
    r17.r13.build = build_checked
    import main_runs as r26  # noqa: E402

    # E3 windows, located in the pickle's order (patients, windows, steps) as step_index.steps
    rawp = pickle.loads(path.read_bytes())
    t = r29m.steps(rawp)
    keys = list(rawp.keys())
    e3w = {(keys[t["rows"][x][0]], t["rows"][x][1]) for x in excl}
    p29 = r17.rre.REPO / st29["output"]
    assert sha(p29) == st29["output_sha256"], "unexpected R29 input"
    raw29 = pickle.loads(p29.read_bytes())
    t29, keys29 = r29m.steps(raw29), list(raw29.keys())
    f_A = {keys29[i] for i in np.unique(t29["pid"][t29["F"]])}        # run A's patients
    del raw29, t29
    C29 = {}
    SPLIT = {}
    C28 = {"parts": {}}

    orig_bc = r26.build_cohorts

    def build_cohorts():
        cohorts, info = orig_bc()
        F_full = cohorts["F"]
        F = {p: ws for p, ws in F_full.items() if p in f_A}          # run A's patients only
        cohorts["F"] = F
        size = lambda D: (len(D), sum(map(len, D.values())),          # noqa: E731
                          sum(len(w["drug_dosage"]) for ws in D.values() for w in ws))
        C29["cohort_built"], C29["cohort_runA_patients"] = size(F_full), size(F)
        assert set(F) == f_A and size(F) == (228, 312, 935), ("C29: cohort", size(F))
        for pid, j in e3w:                                    # the flagged window is the pickle's window
            w, w0 = F[pid][j], rawp[pid][j]
            assert list(w["drug_dosage"]) == list(w0["drug_dosage"])
            assert np.array_equal(np.asarray(w["state"], float), np.asarray(w0["state"], float), equal_nan=True)
        F3 = {}
        for pid, ws in F.items():
            keep = [w for j, w in enumerate(ws) if (pid, j) not in e3w]
            if keep:
                F3[pid] = keep
        cohorts["F3"] = F3
        C29["F3"] = size(F3)
        assert size(F3) == (223, 298, 883), ("C29: F3", size(F3))
        SPLIT[id(F3)] = (F, F3)
        info["F3"] = {"from": "F restricted to run A's patients", "C29": dict(C29),
                      "patients_outside_runA_dropped": len(F_full) - len(F), "E3_windows_removed": len(e3w),
                      "E3_decisions_removed": sum(len(F[p][j]["drug_dosage"]) for p, j in e3w),
                      "patients_removed": len(F) - len(F3), "vital_fill_columns_added": vit_fill,
                      "input": str(path.relative_to(r17.rre.REPO)), "input_sha256": digest}
        return cohorts, info

    orig_split = r26.rcr.split_train_val_test_by_patient

    def split3(data_dict, *args, **kw):
        base = SPLIT.get(id(data_dict))
        if base is None:
            return orig_split(data_dict, *args, **kw)
        F, F3 = base
        tr, va, te, ids = orig_split(F, *args, **kw)          # partition of the cohort F patient list
        assert set(F) == f_A
        ref = orig_split({p: None for p in f_A}, *args, **kw)[:3]   # run A's partition (same list, same seed)
        assert all(set(x) == set(y) for x, y in zip((tr, va, te), ref)), "C29: partition differs from run A"
        parts = [{p: F3[p] for p in part if p in F3} for part in (tr, va, te)]
        kept = {str(p) for p in F3}
        ids3 = {k: [p for p in v if p in kept] for k, v in ids.items()}
        C28["parts"][str(kw.get("seed", args[3] if len(args) > 3 else None))] = {
            n: {"runA": len(part), "S3": len(p3), "removed": len(part) - len(p3)}
            for n, part, p3 in zip(("train", "val", "test"), (tr, va, te), parts)}
        return (*parts, ids3)

    r26.build_cohorts = build_cohorts
    r26.rcr.split_train_val_test_by_patient = split3
    r26.RUNS["S3b"] = ("F3", "mask", LEARNERS)
    r26.RESTRICTED_RUNS = (*r26.RESTRICTED_RUNS, "S3b")
    if a.check_only:                                           # C29 without fitting
        r26.r11.install()                                      # the installs r26.main makes before build_cohorts
        r17.install17()
        r26.install26()
        cohorts, info = r26.build_cohorts()
        for s in seeds:
            r26.rcr.split_train_val_test_by_patient(cohorts["F3"], seed=s)
        removed = {s: sum(v["removed"] for v in p.values()) for s, p in C28["parts"].items()}
        assert all(v == 5 for v in removed.values()), removed
        out_c = {"C29": C29, "parts": C28["parts"], "seeds": seeds, "vital_fill_columns_added": vit_fill}
        (root / "S3b_C29.json").parent.mkdir(parents=True, exist_ok=True)
        (root / "S3b_C29.json").write_text(json.dumps(out_c, indent=1))
        print("C29 PASS", C29, "removed per seed", sorted(set(removed.values())), flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    cfg = {"input": str(path), "input_sha256": digest,
           "seeds": seeds, "E3_windows": len(e3w), "vital_fill_columns_added": vit_fill,
           "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "code": {p.name: sha(p) for p in [Path(__file__), HERE / "main_runs.py", HERE / "protocol_state22.py",
                                             HERE / "protocol_aux.py", HERE / "step_index.py"]}}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (root / f"r30b_config_{stamp}_{seeds[0]}.json").write_text(json.dumps(cfg, indent=1))
    sys.argv = [r26.__file__, "--run", "S3b", "--seeds", *map(str, seeds), "--out-root", str(root), "--log", a.log]
    r26.main()
    assert calls, "protocol_aux.build was never called through the check"
    cfg.update(build_calls=calls, C28_parts=C28["parts"], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    (root / f"r30b_config_{stamp}_{seeds[0]}.json").write_text(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
