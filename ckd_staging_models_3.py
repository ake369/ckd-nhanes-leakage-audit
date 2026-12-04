"""
CKD staging: models, explanation stability, fairness
----------------------------------------------------
Input : nhanes_ckd_staging.csv  (from nhanes_ckd_prep.py)
Run   : pip install pandas numpy scikit-learn scipy matplotlib shap lightgbm
        python ckd_staging_models.py [path_to_csv]
Output: results/ folder with CSV tables and figures.

Design choices (state them in the paper):
- Inputs EXCLUDE creatinine, eGFR, age, sex (they define the label -> leakage).
- Age group, sex, race are used ONLY for fairness grouping.
- Imputation and scaling live inside the pipeline, so they are fit on
  training folds only.
- Repeated stratified 5-fold CV; confidence intervals over repeats x folds.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (cohen_kappa_score, f1_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")
OUT = "results"
os.makedirs(OUT, exist_ok=True)
SEED = 42

CSV = sys.argv[1] if len(sys.argv) > 1 else "nhanes_ckd_staging.csv"
df = pd.read_csv(CSV)
df = df[df["stage"].notna()].reset_index(drop=True)

FEATURES = [c for c in ["hemoglobin", "serum_albumin", "bun", "uric_acid",
                        "glucose", "bmi", "hba1c", "acr", "diabetes"]
            if c in df.columns]
GROUPS = [c for c in ["sex", "age_group", "race"] if c in df.columns]

le = LabelEncoder()
y = le.fit_transform(df["stage"])
CLASSES = list(le.classes_)
X = df[FEATURES].copy()
if "acr" in X:                      # ACR is heavily right-skewed
    X["acr"] = np.log1p(X["acr"])

print("Features:", FEATURES)
print("Classes:", CLASSES, np.bincount(y))


# ----------------------------------------------------------------- models
def make_model(name, imputer="median", feats=None):
    feats = feats or FEATURES
    imp = {"median": SimpleImputer(strategy="median"),
           "knn": KNNImputer(n_neighbors=5)}[imputer]
    pre = ColumnTransformer([("num", Pipeline([("imp", imp),
                                               ("sc", StandardScaler())]),
                              feats)])
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                     min_samples_leaf=3, n_jobs=-1,
                                     random_state=SEED)
    elif name == "lgbm":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                             class_weight="balanced", verbose=-1,
                             random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


MODELS = ["logreg", "rf"]
try:
    import lightgbm  # noqa: F401
    MODELS.append("lgbm")
except ImportError:
    print("lightgbm not installed -> skipping it")

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


def metrics(y_true, y_pred):
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        "macro_recall": recall_score(y_true, y_pred, average="macro"),
    }


def ci(a):
    a = np.asarray(a)
    return a.mean(), np.percentile(a, 2.5), np.percentile(a, 97.5)


# ------------------------------------- RQ1: performance without leakage
print("\n== RQ1: model comparison ==")
rows, oof_store = [], {}
for m in MODELS:
    fold_metrics, oof = [], np.full(len(y), -1)
    for tr, te in cv.split(X, y):
        pipe = make_model(m).fit(X.iloc[tr], y[tr])
        pred = pipe.predict(X.iloc[te])
        fold_metrics.append(metrics(y[te], pred))
        oof[te] = pred                       # last repeat overwrites; fine for tables
    oof_store[m] = oof
    fm = pd.DataFrame(fold_metrics)
    row = {"model": m}
    for k in fm:
        mean, lo, hi = ci(fm[k])
        row[k] = f"{mean:.3f} [{lo:.3f}-{hi:.3f}]"
    rows.append(row)
perf = pd.DataFrame(rows)
perf.to_csv(f"{OUT}/rq1_performance.csv", index=False)
print(perf.to_string(index=False))
BEST = max(MODELS, key=lambda m: f1_score(y, oof_store[m], average="macro"))
print("Best model by macro-F1:", BEST)


# ------------------------------------------------ leakage audit (RQ0)
print("\n== LEAKAGE AUDIT: with vs without label-defining variables ==")
LEAKY = [c for c in ["creatinine", "age", "female"] if c in df.columns]
if len(LEAKY) == 3:
    XL = X.copy()
    for c in LEAKY:
        XL[c] = df[c].values
    cv1 = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED)
    audit = []
    for m in MODELS:
        for label, feats in [("A markers only (leakage-free)", FEATURES),
                             ("B + age and sex (no creatinine)",
                              FEATURES + ["age", "female"]),
                             ("C + age, sex and creatinine",
                              FEATURES + LEAKY)]:
            sc = []
            for tr, te in cv1.split(XL, y):
                p = make_model(m, feats=feats).fit(XL.iloc[tr], y[tr])
                sc.append(metrics(y[te], p.predict(XL.iloc[te])))
            sc = pd.DataFrame(sc).mean()
            audit.append({"model": m, "inputs": label,
                          "macro_f1": sc["macro_f1"],
                          "weighted_kappa": sc["weighted_kappa"]})
    audit = pd.DataFrame(audit)
    audit.round(3).to_csv(f"{OUT}/rq0_leakage_audit.csv", index=False)
    print(audit.round(3).to_string(index=False))
else:
    print("creatinine/age/female missing from CSV -> audit skipped")


# ------------------------------------------ RQ2: explanation stability
print("\n== RQ2: SHAP / importance stability ==")


def importance_vector(pipe, Xte, yte):
    """Mean |SHAP| per feature if shap works, else permutation importance."""
    try:
        import shap
        clf = pipe.named_steps["clf"]
        Xt = pipe.named_steps["pre"].transform(Xte)
        if BEST in ("rf", "lgbm"):
            sv = shap.TreeExplainer(clf).shap_values(Xt)
        else:
            sv = shap.LinearExplainer(clf, Xt).shap_values(Xt)
        sv = np.array(sv)
        # collapse class / sample axes -> per-feature mean |SHAP|
        axes = tuple(i for i in range(sv.ndim)
                     if sv.shape[i] != len(FEATURES))
        return np.abs(sv).mean(axis=axes)
    except Exception:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(pipe, Xte, yte, n_repeats=3,
                                   random_state=SEED, scoring="f1_macro")
        return r.importances_mean


vecs = []
sub_rng = np.random.default_rng(SEED)
for k, (tr, te) in enumerate(cv.split(X, y), 1):
    pipe = make_model(BEST).fit(X.iloc[tr], y[tr])
    idx = te if len(te) <= 1000 else sub_rng.choice(te, 1000, replace=False)
    vecs.append(importance_vector(pipe, X.iloc[idx], y[idx]))  # 1000-row subsample: SHAP is slow
    print(f"  importance fold {k}/15 done", flush=True)
V = np.array(vecs)                                    # (folds, features)
imp_table = pd.DataFrame({"feature": FEATURES, "mean_importance": V.mean(0),
                          "sd": V.std(0)}).sort_values("mean_importance",
                                                       ascending=False)
imp_table.to_csv(f"{OUT}/rq2_importance.csv", index=False)

# pairwise Spearman rank correlation and top-3 overlap across folds
rhos, overlaps = [], []
for i in range(len(V)):
    for j in range(i + 1, len(V)):
        rhos.append(spearmanr(V[i], V[j]).correlation)
        overlaps.append(len(set(np.argsort(-V[i])[:3]) &
                            set(np.argsort(-V[j])[:3])) / 3)
stab = {"mean_spearman": np.nanmean(rhos),
        "mean_top3_overlap": np.mean(overlaps)}
pd.Series(stab).to_csv(f"{OUT}/rq2_stability.csv")
print(imp_table.to_string(index=False))
print("Stability:", {k: round(v, 3) for k, v in stab.items()})


# ----------------------------------------------------- RQ3: fairness
print("\n== RQ3: subgroup performance (out-of-fold predictions) ==")
pred = oof_store[BEST]
fair_rows = []
for g in GROUPS:
    for level, idx in df.groupby(g).groups.items():
        idx = np.array(list(idx))
        if len(idx) < 30:
            continue
        fair_rows.append({
            "attribute": g, "group": level, "n": len(idx),
            "macro_recall": recall_score(y[idx], pred[idx], average="macro"),
            "macro_f1": f1_score(y[idx], pred[idx], average="macro"),
            "weighted_kappa": cohen_kappa_score(y[idx], pred[idx],
                                                weights="quadratic"),
        })
fair = pd.DataFrame(fair_rows)
gaps = (fair.groupby("attribute")["macro_recall"]
        .agg(lambda s: s.max() - s.min()).rename("recall_gap"))
fair.round(3).to_csv(f"{OUT}/rq3_fairness.csv", index=False)
gaps.round(3).to_csv(f"{OUT}/rq3_gaps.csv")
print(fair.round(3).to_string(index=False))
print("Max recall gap by attribute:\n", gaps.round(3))


# ------------------------------------ RQ4: missingness / imputation
print("\n== RQ4: robustness to extra missingness ==")
rng = np.random.default_rng(SEED)
rq4 = []
for frac in [0.0, 0.1, 0.2, 0.3, 0.4]:
    for imp in ["median", "knn"]:
        scores = []
        for tr, te in cv.split(X, y):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            Xtr = Xtr.mask(rng.random(Xtr.shape) < frac)   # random MCAR masking
            Xte = Xte.mask(rng.random(Xte.shape) < frac)
            pipe = make_model(BEST, imputer=imp).fit(Xtr, y[tr])
            scores.append(f1_score(y[te], pipe.predict(Xte), average="macro"))
        rq4.append({"extra_missing": frac, "imputer": imp,
                    "macro_f1": np.mean(scores), "sd": np.std(scores)})
rq4 = pd.DataFrame(rq4)
rq4.round(3).to_csv(f"{OUT}/rq4_missingness.csv", index=False)
print(rq4.round(3).to_string(index=False))

print(f"\nDone. Tables saved in ./{OUT}/")
