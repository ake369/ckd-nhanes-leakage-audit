"""
BUN ablation for the leakage-aware CKD staging paper (NHANES).

Runs the same protocol as Table 6 (repeated stratified 5-fold CV, 3 repeats,
seed 42, median imputation + standardisation fitted on training folds only,
balanced class weights) for three input sets:

    A          : nine routine markers (as in the paper)
    A_no_BUN   : set A without blood urea nitrogen
    POC        : point-of-care-feasible markers only

Outputs
    bun_ablation_per_fold.csv   one row per model x set x fold
    bun_ablation_summary.csv    mean and 2.5th-97.5th percentile over 15 folds
    bun_ablation_table.tex      ready-to-paste LaTeX table

Usage
    python run_bun_ablation.py --data path/to/analysis_file.csv
    python run_bun_ablation.py --data analysis.csv --label stage4
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except ImportError:
    HAVE_LGBM = False

SEED = 42

# ----------------------------------------------------------------------------
# Feature sets (NHANES variable names). Edit here if your column names differ.
# ----------------------------------------------------------------------------
DIAB = "diabetes"   # 0/1 or yes/no diabetes column in nhanes_ckd_staging.csv
SET_A = ["hemoglobin", "serum_albumin", "bun", "uric_acid", "glucose",
         "bmi", "hba1c", "log_ACR", DIAB]
FEATURE_SETS = {
    "A (routine markers)": SET_A,
    "A without BUN": [f for f in SET_A if f != "bun"],
    "Point-of-care": ["hemoglobin", "hba1c", "bmi", "log_ACR", DIAB],
}

# Ordered class labels. Order matters for the quadratic weighted kappa.
CLASS_ORDER = ["G1", "G2", "G3", "G4-5"]


def load_data(path, label_col):
    df = pd.read_csv(path)

    # log(1 + ACR) if only the raw ACR column is present
    if "log_ACR" not in df.columns:
        src = next((c for c in ("acr", "URDACT") if c in df.columns), None)
        if src is None:
            sys.exit("No 'log_ACR', 'acr' or 'URDACT' column found in the data file.")
        df["log_ACR"] = np.log1p(df[src])

    # Diabetes must end up numeric 0/1 (NaN allowed; imputed inside the pipeline).
    print(f"Diabetes column '{DIAB}' values: {df[DIAB].value_counts(dropna=False).to_dict()}")
    if not pd.api.types.is_numeric_dtype(df[DIAB]):
        txt = df[DIAB].astype(str).str.strip().str.lower()
        df[DIAB] = txt.map({"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0})
        print("Note: text diabetes values mapped to 1 = yes, 0 = no; anything else -> missing.")
    elif not set(df[DIAB].dropna().unique()).issubset({0, 1}):
        # raw NHANES DIQ010 codes: 1 yes, 2 no, 3 borderline, 7/9 refused/unknown
        df[DIAB] = df[DIAB].map({1: 1, 2: 0, 3: 0})
        print("Note: raw DIQ010 codes recoded as 1 = yes, 0 = no/borderline, 7/9 -> missing.")

    if label_col not in df.columns:
        sys.exit(f"Label column '{label_col}' not found. Columns: {list(df.columns)}")

    y_raw = df[label_col]
    if not pd.api.types.is_numeric_dtype(y_raw):
        y_norm = y_raw.astype(str).str.replace("–", "-").str.strip()
        unknown = set(y_norm.unique()) - set(CLASS_ORDER)
        if unknown:
            sys.exit(f"Unexpected label values {unknown}. Expected {CLASS_ORDER}.")
        y = y_norm.map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy()
    else:
        y = y_raw.to_numpy().astype(int)  # assumes 0..3 already ordered G1..G4-5

    missing = [f for f in SET_A if f not in df.columns]
    if missing:
        sys.exit(f"Missing feature columns: {missing}")
    return df, y


def make_models():
    models = {
        # L2 penalty is the default in every scikit-learn version, so it is not set explicitly
        "LR": LogisticRegression(max_iter=2000,
                                 class_weight="balanced", random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                     class_weight="balanced", n_jobs=-1,
                                     random_state=SEED),
    }
    if HAVE_LGBM:
        models["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                            class_weight="balanced",
                                            random_state=SEED, verbose=-1)
    else:
        print("Warning: lightgbm not installed; skipping LightGBM "
              "(pip install lightgbm).")
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="processed analysis CSV")
    ap.add_argument("--label", default="stage",
                    help="column holding the 4-class target (G1, G2, G3, G4-5 or 0-3)")
    args = ap.parse_args()

    df, y = load_data(args.data, args.label)
    print(f"Loaded {len(df):,} participants; class counts: {np.bincount(y)}")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    splits = list(cv.split(np.zeros(len(y)), y))  # identical splits for every set and model

    rows = []
    for set_name, feats in FEATURE_SETS.items():
        X = df[feats].to_numpy(dtype=float)
        for model_name, model in make_models().items():
            t0 = time.time()
            for fold, (tr, te) in enumerate(splits):
                pipe = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler(), model)
                pipe.fit(X[tr], y[tr])
                pred = pipe.predict(X[te])
                rows.append({
                    "set": set_name, "model": model_name, "fold": fold,
                    "macro_f1": f1_score(y[te], pred, average="macro"),
                    "weighted_kappa": cohen_kappa_score(y[te], pred, weights="quadratic"),
                    "macro_recall": recall_score(y[te], pred, average="macro"),
                })
            print(f"  {set_name:22s} {model_name:9s} done in {time.time() - t0:5.1f}s")

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv("bun_ablation_per_fold.csv", index=False)

    metrics = ["macro_f1", "weighted_kappa", "macro_recall"]
    summ = (per_fold.groupby(["set", "model"], sort=False)[metrics]
            .agg(["mean", lambda s: s.quantile(0.025), lambda s: s.quantile(0.975)]))
    summ.columns = [f"{m}_{s}" for m in metrics for s in ("mean", "p2.5", "p97.5")]
    summ = summ.reset_index()
    summ.to_csv("bun_ablation_summary.csv", index=False)

    # Console summary
    print("\nMean [2.5th-97.5th percentile] over 15 folds")
    for _, r in summ.iterrows():
        cells = [f"{r[m+'_mean']:.3f} [{r[m+'_p2.5']:.3f}-{r[m+'_p97.5']:.3f}]" for m in metrics]
        print(f"{r['set']:22s} {r['model']:9s} F1 {cells[0]}  kappa {cells[1]}  recall {cells[2]}")

    # LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\caption{Performance of leakage-free input sets with and without blood urea "
        r"nitrogen (BUN). Mean over 15 folds; the range in brackets is the "
        r"2.5th--97.5th percentile.}\label{tab:bun}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Input set & Model & Macro-F1 & Weighted $\kappa$ & Macro-recall\\",
        r"\midrule",
    ]
    prev = None
    for _, r in summ.iterrows():
        set_cell = r["set"] if r["set"] != prev else ""
        if prev is not None and r["set"] != prev:
            lines.append(r"\midrule")
        prev = r["set"]
        cells = [f"{r[m+'_mean']:.3f} [{r[m+'_p2.5']:.3f}--{r[m+'_p97.5']:.3f}]" for m in metrics]
        lines.append(f"{set_cell} & {r['model']} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open("bun_ablation_table.tex", "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\nSaved bun_ablation_per_fold.csv, bun_ablation_summary.csv, bun_ablation_table.tex")


if __name__ == "__main__":
    main()
