#!/bin/sh
# Every simulation run of the paper.  Output goes to runs/ (one JSON file per run; finished runs are skipped).
#   sh run_all.sh           print the job list, one command per line
#   sh run_all.sh | tr '\n' '\0' | xargs -0 -n 1 -P 8 sh -c      run it with 8 workers
# The jobs of stage 2 read the output of stage 1: run `sh run_all.sh 1` first, then `sh run_all.sh 2`.
# K-O at N = 5000 is the slowest part by far.
# Afterwards: python collect.py, then paper/biometrics/scripts (see the README).
cd "$(dirname "$0")" || exit 1
stage=${1:-all}
PY=${PYTHON:-python}
S="--src ../../src/simulation"
T="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
if [ "$stage" != 2 ]; then
  for N in 100 500 1000 5000; do for s in $(seq 0 49); do
    for rho in 1 0.8 0.6 0.4 0.2; do
      echo "$T $PY main_linear.py $S --N $N --seed $s --rho $rho --out runs/main_linear"
      echo "$T $PY main_nonlinear.py $S --setting Nonlinear --N $N --seed $s --rho $rho --out runs/main_nonlinear"
    done
    echo "$T $PY main_linear.py $S --N $N --seed $s --dwl --out runs/main_linear"
    echo "$T $PY main_nonlinear.py $S --setting Nonlinear --N $N --seed $s --dwl --out runs/main_nonlinear"
    for st in Linear Nonlinear; do
      echo "$T $PY comparators.py $S --setting $st --N $N --seeds $s --out runs/comparators"
      for m in LO KO; do
        echo "$T $PY olearning.py $S --setting $st --N $N --seeds $s --prop const --methods $m --out runs/olearning/$m"
      done
    done
  done; done
  for st in Linear Nonlinear; do for N in 100 500 1000; do for c in aligned b1.2; do for s in $(seq 600 649); do
    echo "$T $PY critic_ablation.py $S --setting $st --N $N --seed $s --cond $c --out runs/critic_ablation"
  done; done; done; done
  for st in Linear Nonlinear; do for N in 100 500 1000; do for d in 0.7 1.2; do for s in $(seq 1000 1049); do
    echo "$T $PY second_run.py $S --setting $st --N $N --seed $s --delta $d --out runs/second_run"
  done; done; done; done
fi
if [ "$stage" != 1 ]; then
  for st in Linear Nonlinear; do for N in 100 500 1000; do for c in aligned b1.2; do for s in $(seq 600 649); do
    echo "$T $PY reconstruction.py $S --setting $st --N $N --seed $s --cond $c --out runs/reconstruction"
  done; done; done; done
  for rho in 1 0.8 0.6 0.4 0.2; do for s in $(seq 0 49); do
    echo "$T $PY ablation_linear.py $S --setting Linear --rho $rho --seeds $s --ref-lin runs/main_linear --out runs/ablation_linear"
    echo "$T $PY ablation_nonlinear.py $S --setting Nonlinear --rho $rho --seeds $s --ref-nl runs/main_nonlinear --out runs/ablation_nonlinear"
    for st in Linear Nonlinear; do
      echo "$T $PY ablation_no_critic.py $S --setting $st --rho $rho --seeds $s --ref-lin runs/main_linear --ref-nl runs/main_nonlinear --out runs/ablation_no_critic"
    done
  done; done
fi
