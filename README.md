# DASH-IDR

Code and aggregate results for *Learning Individualized Dose Rules from Delayed Outcomes with Auxiliary Guidance* (Kuancheng Ye, Hanwen Ye and Annie Qu): the DASH-IDR learner and its comparators, the simulation studies, and the tirzepatide application.

The repository holds no patient-level data. Every figure and table of the paper can be rebuilt from the aggregate results stored here; refitting the tirzepatide models needs the restricted records described in [data/README.md](data/README.md).

## Layout

| Path | Contents |
|---|---|
| `src/simulation/` | data generator, networks and losses used by the simulations |
| `src/real_data/` | learners, preprocessing and propensity models used by the tirzepatide analysis |
| `experiments/simulation/` | simulation runs, and `collect.py`, which turns their output into the CSV files in `evidence/` |
| `experiments/tirzepatide/` | tirzepatide runs, fitted-Q evaluation, and split-level results (`results_main/`, `results_s3/`) |
| `paper/biometrics/` | figure and table scripts, their inputs (`evidence/`) and output (`assets/`, `tables/`) |

The code is the part of the project that produced the results in the paper. Files were renamed for the release, and branches for analyses that are not in the paper were removed. Short labels such as `C29` or `C52a` in the code and in the JSON output name internal consistency checks, for example that a refitted model reproduces the stored one; `r26`, `r27`, `r29` and `r30` are internal names of runs and appear in some file names.

## Install

Python 3.12:

```
pip install -r requirements.txt
```

## Rebuild the figures and tables

```
sh paper/biometrics/build.sh
```

This reads the stored results, refits nothing, and takes about a minute. `PYTHON=/path/to/python` selects the interpreter.

| Paper item | File | Script |
|---|---|---|
| Figure 1(a), Web Figure 2, Web Tables 4–7 | `assets/sim51_values_all`, `assets/sim51_gap_allN`, `tables/sim51_*.tex` | `scripts/build_simulation.py` |
| Figure 1(b) | `assets/sim51_fig1_gaps` | `scripts/build_simulation_gaps.py` |
| Figure 2, Web Figure 4 | `assets/critic_54_diff`, `assets/critic_54_values` | `experiments/simulation/plot_critic.py` |
| Web Table 10 | `tables/critic_54.tex` | `scripts/build_critic.py` |
| Web Table 11 | `tables/sim_recon.tex` | `scripts/build_reconstruction.py` |
| Web Tables 12 and 13 | `tables/sim_shift61.tex`, `tables/sim_shift61_more.tex` | `scripts/build_second_run.py` |
| Web Figure 3, Web Table 8 | `assets/ablation_52`, `tables/ablation_52.tex` | `scripts/build_ablation.py` |
| Web Table 9 | `tables/alpha0_53.tex` | `scripts/build_no_critic.py` |
| Figure 3, Table 3, Web Figures 5 and 6, Web Tables 17–20 | `assets/realdata_*`, `tables/realdata_*.tex` | `scripts/build_realdata.py` |
| Sensitivity analyses S1–S3 (Web Appendix P.7) | `results_main/r26_S1_summary.txt`, `results_main/r26_S2_summary.txt`, `results_s3/r30_summary_S3b.txt` | `experiments/tirzepatide/summarize_main.py`, `summarize_s1_s2.py`, `summarize_s3.py` |

## Simulations

Each run is one command that writes one JSON file; a finished run is skipped. `run_all.sh` prints the complete job list, and the second stage reads the output of the first.

```
cd experiments/simulation
sh run_all.sh 1 | tr '\n' '\0' | xargs -0 -n 1 -P 8 sh -c
sh run_all.sh 2 | tr '\n' '\0' | xargs -0 -n 1 -P 8 sh -c
python collect.py
```

`collect.py` overwrites the CSV files in `paper/biometrics/evidence/`. A single replication:

```
python main_linear.py --src ../../src/simulation --N 100 --seed 0 --rho 0.6 --out runs/main_linear
```

| Script | Produces |
|---|---|
| `main_linear.py`, `main_nonlinear.py` | DASH-IDR, AUX-IDR and DWL-IDR (`--dwl`) |
| `comparators.py` | Grid-SOWL, Grid-SAL and Broadcast-Q |
| `olearning.py` | L-O and K-O |
| `ablation_linear.py`, `ablation_nonlinear.py` | component ablation at N = 1000 |
| `ablation_no_critic.py` | arm without the critic at N = 1000 |
| `critic_ablation.py` | shared-bias design with the primary-trained, auxiliary-trained and no critic |
| `reconstruction.py` | version of DASH-IDR whose step weight uses the reconstructed primary step reward instead of the auxiliary reward; reads the output of `critic_ablation.py` |
| `second_run.py` | second run of the shared-bias design with every setting fixed in advance: DWL-IDR, AUX-IDR, DASH-IDR, the no-critic and the primary-reconstruction versions, seeds 1000–1049, auxiliary shifts .7 and 1.2 |

The stored results come from a Linux server. On another platform the simulated data are the same, but rounding differences grow during training, so a single replication can differ from the stored one, most visibly at N = 100 in the nonlinear setting. The CSV files in `evidence/` hold the values reported in the paper.

## Tirzepatide analysis

`results_main/` and `results_s3/` hold, for each of the 30 patient-level partitions and each learner, the selected tuning parameters, the fitted-Q values and the rare-dose shares. With the restricted data in place, `run_all.sh` in `experiments/tirzepatide/` prints the commands that refit everything. The stored fits were run on a Mac (Apple silicon) on the CPU with one thread per process.

| Script | Produces |
|---|---|
| `build_windows.py` | windows, doses and HbA1c rewards from OMOP tables |
| `run.py --job r26 --run A` | DASH-IDR, DWL-IDR and the matched component variants (`results_main/A`) |
| `run.py --job r27 --run main` | the other six learners and behavior cloning (`results_main/r27`) |
| `run.py --job r26 --run S1`, `--run S2` | sensitivity analyses S1 (same-day decisions collapsed) and S2 (missing BMI rewards filled) |
| `run_s3.py` | sensitivity analysis S3 (pre-dose timing; `results_s3/S3b`) |
| `bmi_hba1c_correlation.py` | training-set correlation of the BMI and HbA1c rewards |

In the result files, `V1` is DWL-IDR, `V2` adds the BMI term, `V3` is DASH-IDR, `V4` uses the BMI-trained critic, and `DWL` is the original, unweighted DWL-IDR.

## Versions

- **1.1.0** (2026-12-05), for the revised paper: the second run of the shared-bias design (`second_run.py`, Web Tables 12 and 13); Figure 3 now shows the paired component contrasts, and the component tables give the probability moved by the support restriction (`build_realdata.py`); table, figure and appendix numbers follow the revised paper. No stored result of 1.0.0 changed.
- **1.0.0** (2026-12-04): first release.

## Citation

Ye, K., Ye, H. and Qu, A. (2026). DASH-IDR: Software and replication materials, version 1.1.0.
