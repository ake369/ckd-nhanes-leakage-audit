"""
NHANES -> CKD staging dataset
-----------------------------
Downloads NHANES files for several cycles, merges them on SEQN,
computes eGFR (CKD-EPI 2021, race-free), and derives G-stages and
albuminuria (A) categories.

Run:   pip install pandas numpy requests
       python nhanes_ckd_prep.py
Output: nhanes_ckd_staging.csv  (+ nhanes_raw/ cache of downloaded files)

If automatic download fails (firewall), download the .xpt files manually
from https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx and put them in
./nhanes_raw/ using the same names (e.g. DEMO_J.xpt).
"""
import os
import numpy as np
import pandas as pd
import requests

# cycle suffix -> start year used in the CDC URL
CYCLES = {"G": 2011, "H": 2013, "I": 2015, "J": 2017, "L": 2021}
RAW_DIR = "nhanes_raw"
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{sfx}.xpt"

# component -> columns to keep (SEQN always kept)
COMPONENTS = {
    "DEMO": ["RIAGENDR", "RIDAGEYR", "RIDRETH3", "WTMEC2YR", "WTMECPRP"],
    "BIOPRO": ["LBXSCR", "LBXSAL", "LBXSBU", "LBXSUA", "LBXSGL"],
    "CBC": ["LBXHGB"],
    "ALB_CR": ["URXUMA", "URXUCR", "URDACT"],
    "GHB": ["LBXGH"],
    "BMX": ["BMXBMI"],
    "DIQ": ["DIQ010"],
}


def fetch(name, sfx, year):
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{name}_{sfx}.xpt")
    if not os.path.exists(path):
        url = BASE.format(year=year, name=name, sfx=sfx)
        last = None
        for attempt in range(4):              # retry on timeouts
            try:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                with open(path, "wb") as f:
                    f.write(r.content)
                last = None
                break
            except Exception as e:
                last = e
                print(f"  retry {attempt + 1} for {name}_{sfx}")
        if last is not None:
            raise last
    return pd.read_sas(path, format="xport", encoding="utf-8")


def load_cycle(sfx, year):
    merged = None
    for comp, cols in COMPONENTS.items():
        try:
            df = fetch(comp, sfx, year)
        except Exception as e:
            print(f"  skip {comp}_{sfx}: {e}")
            continue
        keep = ["SEQN"] + [c for c in cols if c in df.columns]
        df = df[keep]
        merged = df if merged is None else merged.merge(df, on="SEQN", how="left")
    merged["cycle"] = f"{year}-{year + 1}" if sfx != "L" else "2021-2023"
    return merged


def egfr_ckdepi_2021(scr, age, female):
    """CKD-EPI 2021 creatinine equation (race-free). scr in mg/dL."""
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = (142
            * np.minimum(ratio, 1.0) ** alpha
            * np.maximum(ratio, 1.0) ** -1.200
            * 0.9938 ** age)
    return np.where(female, egfr * 1.012, egfr)


def g_stage(egfr, merge_g3=True):
    bins = [-np.inf, 15, 30, 45, 60, 90, np.inf]
    labels = ["G5", "G4", "G3b", "G3a", "G2", "G1"]
    s = pd.cut(egfr, bins=bins, labels=labels, right=False)
    s = pd.Series(s).astype(object)
    if merge_g3:
        s = s.replace({"G3a": "G3", "G3b": "G3"})
    return s.to_numpy()   # plain array: avoids index misalignment on assignment


def a_category(acr):
    return pd.cut(acr, bins=[-np.inf, 30, 300, np.inf],
                  labels=["A1", "A2", "A3"], right=False)


def main():
    frames = []
    for sfx, year in CYCLES.items():
        print(f"Cycle {sfx} ({year})")
        try:
            frames.append(load_cycle(sfx, year))
        except Exception as e:
            print(f"  cycle failed: {e}")
    df = pd.concat(frames, ignore_index=True)

    df = df.rename(columns={
        "RIAGENDR": "sex_code", "RIDAGEYR": "age", "RIDRETH3": "race_code",
        "LBXSCR": "creatinine", "LBXSAL": "serum_albumin", "LBXSBU": "bun",
        "LBXSUA": "uric_acid", "LBXSGL": "glucose", "LBXHGB": "hemoglobin",
        "URDACT": "acr", "LBXGH": "hba1c", "BMXBMI": "bmi",
        "DIQ010": "diabetes_code",
    })

    # adults with a measured creatinine only
    df = df[(df["age"] >= 18) & df["creatinine"].notna()].copy()

    df["female"] = (df["sex_code"] == 2).astype(int)
    df["sex"] = df["female"].map({1: "Female", 0: "Male"})
    df["race"] = df["race_code"].map({
        1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
        4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other/Multiracial"})
    df["age_group"] = pd.cut(df["age"], [17, 39, 59, 120],
                             labels=["18-39", "40-59", "60+"])
    df["diabetes"] = df["diabetes_code"].map({1: 1, 2: 0, 3: 0})  # 3 = borderline

    df["egfr"] = egfr_ckdepi_2021(df["creatinine"].values,
                                  df["age"].values, df["female"].values == 1)
    df["stage"] = g_stage(df["egfr"].values)          # target: G1,G2,G3,G4,G5
    df["albuminuria"] = a_category(df["acr"].to_numpy())  # optional second target
    df = df.reset_index(drop=True)
    assert df["stage"].notna().all(), "stage column has missing values"

    # columns that DEFINE the label -> exclude from model inputs (leakage)
    leaky = ["creatinine", "egfr", "age", "female", "sex"]
    print("\nStage counts:\n", df["stage"].value_counts().sort_index())
    print("\nMissing % per column:\n",
          (df.isna().mean() * 100).round(1).sort_values(ascending=False).head(12))
    print("\nLeakage columns to drop for RQ1:", leaky)

    # G4 and G5 are very rare -> modelling target merges them (full kept too)
    df["stage_full"] = df["stage"]
    df["stage"] = df["stage"].replace({"G4": "G4-5", "G5": "G4-5"})
    print("\nModelling target counts:\n", df["stage"].value_counts().sort_index())

    out = "nhanes_ckd_staging.csv"
    try:
        df.to_csv(out, index=False)
    except PermissionError:                   # file open in Excel etc.
        out = "nhanes_ckd_staging_new.csv"
        df.to_csv(out, index=False)
        print("Could not overwrite the old CSV (is it open in Excel?).")
    print(f"\nSaved {out}  rows:", len(df))


if __name__ == "__main__":
    main()