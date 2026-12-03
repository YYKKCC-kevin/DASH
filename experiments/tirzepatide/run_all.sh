#!/bin/sh
# Every tirzepatide run of the paper.  Needs the restricted analysis data (data/README.md).
# The released results_main/ and results_s3/ hold the output; this script writes to runs_main/ and runs_s3/ instead.
#   sh run_all.sh           print the job list in the order to run it
#   sh run_all.sh | sh      run it (one worker; the --seeds lists can be split over several)
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python}
T="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
echo "$T $PY run.py --job r26 --run A --out-root runs_main"
echo "$T $PY run.py --job r27 --run main --out-root runs_main/r27 --ref-a runs_main/A"
echo "$T $PY run.py --job r26 --run S1 --out-root runs_main"
echo "$T $PY run.py --job r26 --run S2 --out-root runs_main"
echo "$T $PY run_s3.py --out-root runs_s3"
