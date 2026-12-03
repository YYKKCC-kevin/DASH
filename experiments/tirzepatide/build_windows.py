"""Windows, doses and HbA1c rewards from the OMOP tables (Web Appendix on cohort construction).

dict_all, flow = build_dict_all(make_query(), mappings)

make_query needs the SQLAlchemy URL of an authorized OMOP database.  mappings holds the code maps for gender, race and
ethnicity.  dict_all is {person: [window, ...]} with windows in time order; each window has
    value_diff    HbA1c(t0) - HbA1c(t1), positive = improvement
    drug_dosage   dose codes 1-6 (2.5, 5, 7.5, 10, 12.5, 15 mg) of the exposures that start in [t0, t1)
    state         per exposure: gender, race, ethnicity, age, heart rate, systolic and diastolic pressure
    reward_*      per exposure, positive = improvement, NaN when no measurement is available
The analysis data extend the state to the 22 columns listed in data_manifest.json and use the fixed-height, interpolated
BMI reward; both follow the rules in Web Appendix Q."""
import os
import re

import numpy as np
import pandas as pd

# Measurement concepts (OMOP concept_id).
WEIGHT, HEIGHT = 3025315, 3036277
TC, LDL, HDL, NON_HDL = 3027114, 3028288, 3007070, 3044491
SBP, DBP, HR = 3004249, 3012888, 3027018
A1C, BMI = 0, 1  # internal codes after relabelling
# Units (OMOP unit_concept_id).
OUNCE, POUND, KILOGRAM = 9373, 8739, 9529
INCH, CENTIMETER, METER = 9330, 8582, 9546

DOSE_CODE = {2.5: 1, 5: 2, 7.5: 3, 10: 4, 12.5: 5, 15: 6}
# (dict_all key, concept, sign): reward = sign * (pre - post); HDL is better when it rises.
AUX = [("reward_bmi", BMI, 1), ("reward_cho", TC, 1), ("reward_choldl", LDL, 1),
       ("reward_chononhdl", NON_HDL, 1), ("reward_chohdl", HDL, -1)]
MIN_WINDOW_DAYS = 28   # R4 / C2
AUX_PRE_DAYS = 180     # R6: pre = last value in [s - 180 d, s]
AUX_POST_GRACE = 7     # R6: post = last value in (s, u + 7 d]

TZ_CONCEPTS = "SELECT concept_id FROM concept WHERE concept_name LIKE '%tirzepatide%'"
TZ_PERSONS = "SELECT DISTINCT person_id FROM drug_exposure WHERE drug_concept_id IN (" + TZ_CONCEPTS + ")"


def make_query(url=None):
    """SQL runner for the OMOP database.  The database address is not distributed: pass the
    SQLAlchemy URL of the authorized workbench, or set DASH_IDR_OMOP_URL."""
    from sqlalchemy import create_engine
    url = url or os.environ["DASH_IDR_OMOP_URL"]
    conn = create_engine(url).connect()
    return lambda sql: pd.read_sql(sql, conn)


def load_mappings(path):
    """JSON file {"gender_mapping": {concept_id: code}, "race_mapping": {...}, "eth_mapping": {...}}."""
    import json
    return {k: {int(c): v for c, v in m.items()} for k, m in json.loads(open(path).read()).items()}


def dose_mg(concept_name):
    """'0.5 ML tirzepatide 10 MG/ML Auto-Injector' -> 5.0;  'tirzepatide 2.5 MG/0.5 ML' -> 2.5."""
    n = concept_name.lower()
    m = re.search(r"([\d.]+) ml tirzepatide ([\d.]+) mg/ml", n)
    if m:
        return round(float(m[1]) * float(m[2]), 2)
    m = re.search(r"([\d.]+) mg", n)
    return float(m[1]) if m else np.nan


def load_exposures(query):
    """R1: tirzepatide exposures with a parsable 2.5-15 mg strength, one row per (person, day, dose)."""
    tz = query("SELECT concept_id,concept_name,concept_class_id,standard_concept FROM concept "
               "WHERE concept_name LIKE '%tirzepatide%'")
    exp = query("SELECT person_id,drug_concept_id,drug_exposure_start_date sd,drug_exposure_start_datetime sdt,"
                "drug_exposure_end_date ed,drug_exposure_end_datetime edt,days_supply ds FROM drug_exposure "
                "WHERE drug_concept_id IN (" + TZ_CONCEPTS + ")")
    tz["mg"] = tz.concept_name.map(dose_mg)
    tz["code"] = tz.mg.map(DOSE_CODE)
    x = exp.merge(tz[["concept_id", "code"]], left_on="drug_concept_id", right_on="concept_id")
    flow = {"exposure_rows": len(x), "exposure_persons": x.person_id.nunique(),
            "exposure_rows_without_dose_code": int(x.code.isna().sum())}
    x = x[x.code.notna()].copy()
    x["s"] = pd.to_datetime(x.sdt.fillna(x.sd)).dt.normalize()
    x = x.drop_duplicates(["person_id", "s", "code"]).sort_values(["person_id", "s", "code"])
    flow.update(exposure_rows_dedup=len(x), exposure_persons_dedup=x.person_id.nunique())
    return x, flow


def a1c_concepts(query):
    """R3 / C1: measurement concepts named '...A1c...' whose mean value is in [3, 20] (percent scale)."""
    agg = query("SELECT m.measurement_concept_id cid,c.concept_name nm,m.unit_concept_id u,COUNT(*) n,"
                "AVG(m.value_as_number) mu FROM measurement m JOIN concept c ON c.concept_id=m.measurement_concept_id "
                "WHERE m.person_id IN (" + TZ_PERSONS + ") AND c.concept_name LIKE '%A1c%' "
                "GROUP BY m.measurement_concept_id,c.concept_name,m.unit_concept_id")
    return sorted(agg[agg.nm.str.contains("A1c") & agg.mu.between(3, 20)].cid.unique())


def load_measurements(query, a1c):
    """R2, R3, R8: numeric labs by day; weight -> kg, height -> m, BMI = kg / m^2 (height nearest in time)."""
    concepts = a1c + [WEIGHT, HEIGHT, TC, LDL, HDL, NON_HDL, SBP, DBP, HR]
    m = query("SELECT person_id p,measurement_concept_id c,measurement_date d,value_as_number v,unit_concept_id u "
              "FROM measurement WHERE value_as_number IS NOT NULL AND person_id IN (" + TZ_PERSONS + ") "
              "AND measurement_concept_id IN (%s)" % ",".join(map(str, concepts)))
    m["d"] = pd.to_datetime(m.d)
    u, v = m.u, m.v
    # Unknown unit: keep the old ounce / inch assumption only for values plausible in that unit.
    kg = np.select([u == OUNCE, u == POUND, u == KILOGRAM], [v / 35.274, v * .45359, v],
                   np.where(v.between(1000, 8000), v / 35.274, np.nan))
    metres = np.select([u == INCH, u == CENTIMETER, u == METER], [v * .0254, v / 100, v],
                       np.where(v.between(48, 90), v * .0254, np.nan))
    m.loc[m.c == WEIGHT, "v"] = kg[(m.c == WEIGHT).values]
    m.loc[m.c == HEIGHT, "v"] = metres[(m.c == HEIGHT).values]
    is_a1c = m.c.isin(a1c)
    m.loc[is_a1c & ~m.v.between(3, 20), "v"] = np.nan
    m.loc[is_a1c, "c"] = A1C
    # Same-day duplicates of a concept are averaged.
    m = m.dropna(subset=["v"]).groupby(["p", "c", "d"], as_index=False).v.mean().sort_values("d")
    heights = m[m.c == HEIGHT][["p", "d", "v"]].rename(columns={"v": "h"})
    bmi = pd.merge_asof(m[m.c == WEIGHT], heights, on="d", by="p", direction="nearest").dropna(subset=["h"])
    bmi["v"] = bmi.v / bmi.h ** 2
    bmi = bmi[bmi.v.between(15, 80)]
    bmi["c"] = BMI
    m = pd.concat([m[m.c != WEIGHT], bmi[["p", "c", "d", "v"]]]).sort_values("d")
    return {k: (g.d.values, g.v.values) for k, g in m.groupby(["p", "c"])}


def build_dict_all(query, mappings):
    exposures, flow = load_exposures(query)
    a1c = a1c_concepts(query)
    series = load_measurements(query, a1c)
    persons = query("SELECT person_id p,gender_concept_id g,race_concept_id r,ethnicity_concept_id e,year_of_birth y "
                    "FROM person WHERE person_id IN (" + TZ_PERSONS + ")").set_index("p")
    days = lambda n: np.timedelta64(n, "D")

    def last_in(p, c, lo, hi, open_left=False):
        """Last value of concept c for person p with time in [lo, hi] (or (lo, hi]); NaN if none."""
        if (p, c) not in series:
            return np.nan
        t, v = series[(p, c)]
        keep = ((t > lo) if open_left else (t >= lo)) & (t <= hi)
        return v[keep][-1] if keep.any() else np.nan

    def vital(p, c, s):
        """R7: last value at or before s; else the first value after s.  Second item = source (0, 1, 2 = none)."""
        if (p, c) not in series:
            return np.nan, 2
        t, v = series[(p, c)]
        before = t <= s
        return (v[before][-1], 0) if before.any() else (v[0], 1)

    dict_all, vital_source = {}, []
    for p, x in exposures.groupby("person_id"):
        if (p, A1C) not in series:
            continue
        t, a1c_values = series[(p, A1C)]
        # C2: thin HbA1c dates so consecutive kept dates are >= 28 days apart.
        kept = [0]
        for i in range(1, len(t)):
            if t[i] - t[kept[-1]] >= days(MIN_WINDOW_DAYS):
                kept.append(i)
        starts, codes = x.s.values, x.code.values.astype(int)
        person = persons.loc[p]
        windows = []
        for a, b in zip(kept[:-1], kept[1:]):
            inside = (starts >= t[a]) & (starts < t[b])  # R4: exposure belongs to the window it starts in
            if not inside.any():
                continue
            s = starts[inside]
            step_end = np.append(s[1:], t[b])  # R6: next exposure start, or t1 for the last step
            w = {"value_diff": float(a1c_values[a] - a1c_values[b]), "drug_dosage": [int(c) for c in codes[inside]]}
            for key, concept, sign in AUX:
                w[key] = [float(sign * (last_in(p, concept, si - days(AUX_PRE_DAYS), si)
                                        - last_in(p, concept, si, ui + days(AUX_POST_GRACE), True)))
                          for si, ui in zip(s, step_end)]
            states = []
            for si in s:
                vitals = [vital(p, c, si) for c in (HR, SBP, DBP)]
                vital_source += [z[1] for z in vitals]
                states.append([mappings["gender_mapping"].get(person.g, np.nan),
                               mappings["race_mapping"].get(person.r, np.nan),
                               mappings["eth_mapping"].get(person.e, np.nan),
                               pd.Timestamp(si).year - person.y] + [z[0] for z in vitals])
            w["state"] = states
            windows.append(w)
        if windows:
            dict_all[p] = windows
    flow.update(a1c_concepts=[int(c) for c in a1c],
                persons_with_exposure_and_a1c=sum((p, A1C) in series for p in exposures.person_id.unique()),
                cohort_patients=len(dict_all), cohort_windows=sum(map(len, dict_all.values())),
                cohort_steps=sum(len(w["drug_dosage"]) for ws in dict_all.values() for w in ws),
                vital_source_before_after_none=np.bincount(vital_source, minlength=3).tolist())
    return dict_all, flow


if __name__ == "__main__":
    import pickle
    import sys
    dict_all, flow = build_dict_all(make_query(), load_mappings(sys.argv[1]))
    print(flow)
    with open("dict_all_reclean.pkl", "wb") as fh:
        pickle.dump(dict_all, fh)
