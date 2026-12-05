#!/bin/sh
# Rebuild every figure and table of the paper from the aggregate results in this repository.  No model is refitted.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY ../../experiments/tirzepatide/summarize_main.py
$PY ../../experiments/tirzepatide/summarize_s3.py
$PY scripts/build_simulation.py --evidence sim_51 --tag sim51 --main "Linear:100,Nonlinear:1000" --grid-separate --value-bar se --all-bars
$PY scripts/build_simulation_gaps.py
$PY scripts/build_ablation.py
$PY scripts/build_no_critic.py
$PY scripts/build_critic.py
$PY scripts/build_reconstruction.py
$PY scripts/build_second_run.py
$PY ../../experiments/simulation/plot_critic.py
$PY scripts/build_realdata.py
