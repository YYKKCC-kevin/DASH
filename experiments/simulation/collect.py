#!/usr/bin/env python3
"""Collect the per-run JSON files in runs/ into the per-replication CSV files behind the simulation tables and figures.

python collect.py                     reads runs/, writes paper/biometrics/evidence/
python collect.py --runs R --out E    other locations

  <out>/sim_51/seed_values.csv                      every learner, both settings, every N and rho
  <out>/ablation_52/{seed_values,alpha}.csv         component ablation, N = 1000
  <out>/alpha0_53/seed_values.csv                   no-critic arm, N = 1000
  <out>/critic_54/seed_values.csv                   critic ablation (same as plot_critic.py --extract)
  <out>/reconstruction/seed_values.csv              DASH-IDR (P) and its primary-reconstruction version (R)
  <out>/second_run/seed_values.csv                 second run of the shared-bias design (second_run.py)
An empty rho marks the comparators and references, which do not depend on it."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SETS, RHOS, NS, SEEDS = ("Linear", "Nonlinear"), (0.2, 0.4, 0.6, 0.8, 1.0), (100, 500, 1000, 5000), range(50)
ARMS = ("Observed", "Oracle", "BC", "DWL", "AUX", "A0", "P", "A")


def read(path):
    return json.loads(Path(path).read_text())


def main_table(runs):
    rows = []
    for st in SETS:
        d = runs / f"main_{st.lower()}"
        dash = "DASH_cv" if st == "Linear" else "DASH"
        for N in NS:
            for s in SEEDS:
                def add(method, V, rho=np.nan):
                    rows.append(dict(setting=st, rho=rho, N=N, seed=s, method=method, V=V))
                for rho in RHOS:
                    r = read(d / f"{st}_rho{rho:g}_N{N}_s{s}.json")
                    add("DASH", r[dash]["V"], rho)
                    add("AUX", r["AUX_fix"]["V"], rho)
                r = read(d / f"DWL_{st}_N{N}_s{s}.json")
                for rho in RHOS:
                    add("DWL", r["DWL"]["V"], rho)                    # reads no auxiliary reward: one run serves every rho
                add("Behaviour", r["obr"])
                add("Oracle", r["bestr"])
                r = read(runs / "comparators" / f"{st}_N{N}_s{s}.json")["res"]
                for m in ("Grid-SOWL", "Grid-SAL", "Broadcast-Q"):
                    add(m, r[m]["V"])
                for m in ("LO", "KO"):
                    add(f"{m[0]}-O", read(runs / "olearning" / m / f"{st}_N{N}_s{s}.json")["learners"][m]["V"])
    return pd.DataFrame(rows)


def ablation(runs, main):
    rows, alpha = [], []
    for st in SETS:
        for f in sorted((runs / f"ablation_{st.lower()}").glob(f"{st}_*.json")):
            d = read(f)
            key = dict(setting=d["setting"], rho=d["rho"], seed=d["seed"])
            alpha.append(dict(key, alpha=d["cfg"]["alpha"]))
            rows += [dict(key, method=m, V=r["V"]) for m, r in d["res"].items()]
    x = pd.DataFrame(rows)
    ref = main[(main.N == 1000) & main.method.isin(["DWL", "AUX"])]
    x = pd.concat([x, ref[x.columns]], ignore_index=True)
    return x.sort_values(["setting", "rho", "method", "seed"]), pd.DataFrame(alpha).sort_values(["setting", "rho", "seed"])


def no_critic(runs):
    rows = []
    for f in sorted((runs / "ablation_no_critic").glob("*.json")):
        d = read(f)
        rows.append(dict(setting=d["setting"], rho=d["rho"], seed=d["seed"], alpha=d["cfg"]["alpha"],
                         DASH=d["res"]["DASH"]["V"], A0=d["res"]["A0"]["V"], AUX=d["V_AUX_fix"]))
    return pd.DataFrame(rows).sort_values(["setting", "rho", "seed"])


def critic(runs):
    rows = ["setting,cond,N,seed,arm,V,r_R,r_out"]
    for f in sorted((runs / "critic_ablation").glob("*.json")):
        d = read(f)
        rows += [f"{d['setting']},{d['cond']},{d['N']},{d['seed']},{k},{d['res'][k]['V']:.6f},"
                 f"{d['res'][k]['r_R']:.6f},{d['res'][k]['r_out']:.6f}" for k in ARMS]
    return "\n".join(rows) + "\n"


def reconstruction(runs):
    rows = ["setting,cond,N,seed,arm,V"]
    for st in SETS:
        for c in ("aligned", "b1.2"):
            for N in NS[:3]:
                for s in range(600, 650):
                    d = read(runs / "reconstruction" / f"{st}_{c}_N{N}_s{s}.json")
                    rows += [f"{st},{c},{N},{s},{k},{d['res'][k]['V']!r}" for k in ("P", "R")]
    return "\n".join(rows) + "\n"


def second_run(runs):
    rows = ["setting,delta_a,N,seed,arm,V"]
    for st in SETS:
        for N in NS[:3]:
            for d in (0.7, 1.2):
                for s in range(1000, 1050):
                    r = read(runs / "second_run" / f"{st}_b{d:g}_N{N}_s{s}.json")["res"]
                    rows += [f"{st},{d!r},{N},{s},{k},{r[k]['V']!r}"
                             for k in ("P", "DWL", "A0", "R", "AUX", "Oracle", "Observed", "R_alpha0")]
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "paper" / "biometrics" / "evidence")
    a = ap.parse_args()
    for d in ("sim_51", "ablation_52", "alpha0_53", "critic_54", "reconstruction", "second_run"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    x = main_table(a.runs)
    x.sort_values(["setting", "method", "rho", "N", "seed"]).to_csv(a.out / "sim_51" / "seed_values.csv", index=False,
                                                                  float_format="%.10g")
    v, al = ablation(a.runs, x)
    v.to_csv(a.out / "ablation_52" / "seed_values.csv", index=False, float_format="%.10g")
    al.to_csv(a.out / "ablation_52" / "alpha.csv", index=False)
    no_critic(a.runs).to_csv(a.out / "alpha0_53" / "seed_values.csv", index=False)
    if (a.runs / "critic_ablation").is_dir():
        (a.out / "critic_54" / "seed_values.csv").write_text(critic(a.runs))
    if (a.runs / "reconstruction").is_dir():
        (a.out / "reconstruction" / "seed_values.csv").write_text(reconstruction(a.runs))
    if (a.runs / "second_run").is_dir():
        (a.out / "second_run" / "seed_values.csv").write_text(second_run(a.runs))


if __name__ == "__main__":
    main()
