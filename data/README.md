# Data

No patient-level data are distributed with this repository, and `.gitignore` excludes everything in this folder except this file.

**Simulations** need no input data; `src/simulation/` generates them.

**Tirzepatide analysis.** The records come from the University of California COVID Research Data Set (UC CORDS), a limited data set of electronic health records in the OMOP common data model. Access is granted by the University of California Health system under a data use agreement. The records, and the patient-level data derived from them, cannot be shared.

With authorized access, the analysis data belong in `data/real_data/`:

| File | Contents |
|---|---|
| the files named in `experiments/tirzepatide/data_manifest.json` | dictionaries `{person: [window, ...]}`; each window has the HbA1c reward `value_diff`, the dose codes `drug_dosage`, the per-decision `state` and the BMI reward |
| `s3_windows.json` | for sensitivity analysis S3 only: `{"first_steps": [...], "vitals_newly_missing": [...]}`, the positions of the opening decisions whose HbA1c is dated on the first dose day, and the vital signs (`HR`, `SBP`, `DBP`) that become missing after the rebuild |

`experiments/tirzepatide/build_windows.py` builds the cohort, windows, doses and HbA1c rewards from the OMOP tables. It takes the database address from the environment variable `DASH_IDR_OMOP_URL` and the demographic code maps from a JSON file given on the command line. The 22 state columns, the fixed-height BMI reward and the pre-dose rebuild follow the rules in Web Appendix P of the paper; the manifest lists the column order. The run scripts compare the SHA-256 hash of each input file with the manifest and stop if it differs.
