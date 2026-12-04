"""
External check: train on NHANES, test on the UCI CKD dataset
============================================================
Run (from the folder with the staging CSV):
    python uci_external_check.py nhanes_ckd_staging_new.csv                 # downloads UCI via ucimlrepo
    python uci_external_check.py nhanes_ckd_staging_new.csv --uci path/to/ckd.csv   # or use your copy

Design (state it in the Methods):
- Only variables present in BOTH datasets are used: hemoglobin, blood urea nitrogen (BUN),
  glucose, diabetes (and age in the second variant). UCI has no sex variable, and its
  'albumin' is a urine dipstick grade, so serum albumin / ACR cannot be matched.
- Target: NHANES 'reduced kidney function' = eGFR class G3 or worse (G3, G4-5);
  UCI target = 'ckd'. This mapping is approximate.
- UCI 'blood urea' is converted to BUN by dividing by 2.14 (urea = BUN x 2.14).
  Use --urea-to-bun 1 if you decide the UCI column is already BUN; the script prints
  medians of both datasets so you can check the units.
- Metrics: AUC (threshold-free), plus sensitivity/specificity at a threshold chosen on NHANES
  out-of-fold predictions (Youden), never on UCI. Prevalence differs a lot (NHANES ~8%, UCI 62%),
  so predicted probabilities are not calibrated for UCI.
Output: results/uci_external.csv and results/uci_external_rows.tex
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED, B = 42, 1000
ap = argparse.ArgumentParser()
ap.add_argument("nhanes_csv")
ap.add_argument("--uci", default=None, help="path to the UCI CKD csv (optional)")
ap.add_argument("--urea-to-bun", type=float, default=2.14,
                help="divide UCI blood urea by this to get BUN (use 1 to skip)")
args = ap.parse_args()
os.makedirs("results", exist_ok=True)

# ------------------------------------------------------------------ UCI
if args.uci:
    uci = pd.read_csv(args.uci)
else:
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=336)
        uci = pd.concat([d.data.features, d.data.targets], axis=1)
    except Exception as e:
        raise SystemExit(f"Could not download UCI CKD ({e}).\n"
                         "Download it from https://archive.ics.uci.edu/dataset/336 and run again "
                         "with --uci path/to/file.csv")

uci.columns = [c.strip().lower() for c in uci.columns]
for c in uci.columns:
    if not pd.api.types.is_numeric_dtype(uci[c]):    # works for object and newer string dtypes
        uci[c] = uci[c].astype(str).str.strip().str.lower().replace({"?": np.nan, "": np.nan, "nan": np.nan})
tcol = next((c for c in ["class", "classification"] if c in uci.columns), None)
if tcol is None:
    raise SystemExit("No target column ('class' or 'classification') found in the UCI file.")
y_uci = uci[tcol].astype(str).str.startswith("ckd").astype(int).values
num = lambda c: pd.to_numeric(uci[c], errors="coerce")
U = pd.DataFrame({
    "hemoglobin": num("hemo"),
    "bun": num("bu") / args.urea_to_bun,
    "glucose": num("bgr"),
    "diabetes": uci["dm"].map({"yes": 1, "no": 0}),
    "age": num("age"),
})
keep = ~(U["age"] < 18)                       # NHANES analysis is adults only
U, y_uci = U[keep].reset_index(drop=True), y_uci[keep.values]
print(f"UCI: {len(U)} adults, {y_uci.sum()} ckd ({100 * y_uci.mean():.1f}%)")
print("UCI missing %:", (100 * U.isna().mean()).round(1).to_dict())

# --------------------------------------------------------------- NHANES
nh = pd.read_csv(args.nhanes_csv)
nh = nh[nh["stage"].notna()].reset_index(drop=True)
y_nh = nh["stage"].isin(["G3", "G4-5"]).astype(int).values
print(f"NHANES: {len(nh)} adults, {y_nh.sum()} with G3 or worse ({100 * y_nh.mean():.1f}%)")

print("\nUnit sanity check (medians). Large gaps suggest a unit mismatch:")
chk = pd.DataFrame({
    "NHANES G1-G2": nh.loc[y_nh == 0, ["hemoglobin", "bun", "glucose", "age"]].median(),
    "UCI notckd": U.loc[y_uci == 0, ["hemoglobin", "bun", "glucose", "age"]].median(),
    "NHANES G3+": nh.loc[y_nh == 1, ["hemoglobin", "bun", "glucose", "age"]].median(),
    "UCI ckd": U.loc[y_uci == 1, ["hemoglobin", "bun", "glucose", "age"]].median()})
print(chk.round(1).to_string())


# ---------------------------------------------------------------- models
def make(name):
    clf = (LogisticRegression(max_iter=2000) if name == "logreg" else
           RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED))
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])


def cv_auc(X, y, name):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    a = [roc_auc_score(y[te], make(name).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
         for tr, te in cv.split(X, y)]
    return np.mean(a), np.percentile(a, 2.5), np.percentile(a, 97.5)


VARIANTS = {"4 shared markers": ["hemoglobin", "bun", "glucose", "diabetes"],
            "+ age": ["hemoglobin", "bun", "glucose", "diabetes", "age"]}
rng = np.random.default_rng(SEED)
rows = []
for vname, feats in VARIANTS.items():
    Xn, Xu = nh[feats], U[feats]
    for m in ["logreg", "rf"]:
        n_auc = cv_auc(Xn, y_nh, m)
        u_auc = cv_auc(Xu, y_uci, m)
        # threshold from NHANES out-of-fold predictions (Youden), not from UCI
        oof = cross_val_predict(make(m), Xn, y_nh, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                method="predict_proba")[:, 1]
        fpr, tpr, th = roc_curve(y_nh, oof)
        thr = th[np.argmax(tpr - fpr)]
        p = make(m).fit(Xn, y_nh).predict_proba(Xu)[:, 1]
        auc = roc_auc_score(y_uci, p)
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(p), len(p))
            if y_uci[i].min() != y_uci[i].max():
                bs.append(roc_auc_score(y_uci[i], p[i]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        pred = p >= thr
        rows.append({"variables": vname, "model": m,
                     "nhanes_cv_auc": n_auc[0], "nhanes_lo": n_auc[1], "nhanes_hi": n_auc[2],
                     "uci_external_auc": auc, "uci_lo": lo, "uci_hi": hi,
                     "uci_internal_cv_auc": u_auc[0],
                     "threshold": thr, "sensitivity": (pred & (y_uci == 1)).sum() / (y_uci == 1).sum(),
                     "specificity": ((~pred) & (y_uci == 0)).sum() / (y_uci == 0).sum()})
res = pd.DataFrame(rows)
res.round(3).to_csv("results/uci_external.csv", index=False)
print("\n== Results ==")
print(res.round(3).to_string(index=False))

names = {"logreg": "Logistic regression", "rf": "Random forest"}
tex = ["% Variables & Model & NHANES CV AUC & UCI external AUC [95% CI] & UCI internal CV AUC & Sens. & Spec."]
for r in res.itertuples():
    tex.append(f"{r.variables} & {names[r.model]} & {r.nhanes_cv_auc:.3f} & {r.uci_external_auc:.3f} "
               f"[{r.uci_lo:.3f}--{r.uci_hi:.3f}] & {r.uci_internal_cv_auc:.3f} & "
               f"{r.sensitivity:.2f} & {r.specificity:.2f} \\\\")
open("results/uci_external_rows.tex", "w").write("\n".join(tex))
print("\nSaved results/uci_external.csv and results/uci_external_rows.tex")
