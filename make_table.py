"""
Turn results/*.csv (+ the staging CSV) into ready-to-paste LaTeX table rows.

Run (from the folder that contains results/ and the staging CSV):
    python make_latex_tables.py nhanes_ckd_staging_new.csv
Output: tables_generated.tex  -> copy each block into the matching table
        in manuscript.tex (replace the \todo{} rows).
"""
import sys
import os
import numpy as np
import pandas as pd

R = "results"
CSV = sys.argv[1] if len(sys.argv) > 1 else "nhanes_ckd_staging.csv"
out = []


def tex(s):
    """Escape/prettify group names for LaTeX."""
    s = str(s)
    s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    s = s.replace("60+", r"$\geq$60").replace("-", "--") if s[:2].isdigit() or s == "60+" else s
    return s


def block(title, lines):
    out.append(f"%% ===== {title} =====")
    out.extend(lines)
    out.append("")


def have(f):
    p = os.path.join(R, f)
    if not os.path.exists(p):
        print(f"  (missing {p} -> skipped)")
        return None
    return pd.read_csv(p)


# ---------- Table: leakage-free performance (RQ1) ----------
d = have("rq1_performance.csv")
if d is not None:
    names = {"logreg": "Logistic regression", "rf": "Random forest", "lgbm": "LightGBM"}
    lines = [f"{names.get(r.model, r.model)} & "
             f"{str(r.macro_f1).replace('-', '--')} & "
             f"{str(r.weighted_kappa).replace('-', '--')} & "
             f"{str(r.macro_recall).replace('-', '--')} \\\\"
             for r in d.itertuples()]
    block("Table rq1 (performance, set A)", lines)

# ---------- Table: leakage audit ----------
d = have("rq0_leakage_audit.csv")
if d is not None:
    names = {"logreg": "Logistic regression", "rf": "Random forest", "lgbm": "LightGBM"}
    lines = []
    for m, g in d.groupby("model", sort=False):
        cells = [f"{r.macro_f1:.3f} / {r.weighted_kappa:.3f}" for r in g.itertuples()]
        lines.append(f"{names.get(m, m)} & " + " & ".join(cells) + " \\\\")
    block("Table audit (macro-F1 / weighted kappa; columns A, B, C)", lines)

# ---------- SHAP importance + stability ----------
d = have("rq2_importance.csv")
if d is not None:
    nice = {"bun": "Blood urea nitrogen", "uric_acid": "Uric acid", "hemoglobin": "Hemoglobin",
            "acr": "Albumin-creatinine ratio", "hba1c": "HbA1c", "serum_albumin": "Serum albumin",
            "bmi": "Body mass index", "glucose": "Glucose", "diabetes": "Diabetes"}
    lines = [f"{nice.get(r.feature, r.feature)} & {r.mean_importance:.4f} & {r.sd:.4f} \\\\"
             for r in d.itertuples()]
    block("Table SHAP importance (feature, mean |SHAP|, SD over folds)", lines)
s = have("rq2_stability.csv")
if s is not None:
    s = s.set_index(s.columns[0]).iloc[:, 0]
    block("Table stability", [
        f"Mean pairwise Spearman correlation & {float(s['mean_spearman']):.3f} \\\\",
        f"Mean top-3 feature overlap & {float(s['mean_top3_overlap']):.3f} \\\\"])

# ---------- Fairness ----------
d = have("rq3_fairness.csv")
if d is not None:
    att = {"sex": "Sex", "age_group": "Age (years)", "race": "Race/ethnicity"}
    lines, prev = [], None
    for r in d.itertuples():
        a = att.get(r.attribute, r.attribute)
        a_cell = a if a != prev else ""
        prev = a
        lines.append(f"{a_cell} & {tex(r.group)} & {int(r.n):,}".replace(",", "{,}") +
                     f" & {r.macro_recall:.3f} & {r.macro_f1:.3f} & {r.weighted_kappa:.3f} \\\\")
    block("Table fairness (attribute, group, n, macro-recall, macro-F1, weighted kappa)", lines)
g = have("rq3_gaps.csv")
if g is not None:
    block("Largest macro-recall gap by attribute",
          [f"% {r[0]}: {r[1]:.3f}" for r in g.itertuples(index=False)])

# ---------- Missingness ----------
d = have("rq4_missingness.csv")
if d is not None:
    lines = []
    for f, g in d.groupby("extra_missing"):
        cells = {r.imputer: f"{r.macro_f1:.3f} $\\pm$ {r.sd:.3f}" for r in g.itertuples()}
        lines.append(f"{int(round(f * 100))} & {cells.get('median', '')} & {cells.get('knn', '')} \\\\")
    block("Table missingness (extra missing %, median, KNN)", lines)

# ---------- Baseline characteristics by stage (from the staging CSV) ----------
if os.path.exists(CSV):
    df = pd.read_csv(CSV)
    df = df[df["stage"].notna()]
    order = [c for c in ["G1", "G2", "G3", "G4-5"] if c in set(df["stage"])]

    def med_iqr(x):
        x = x.dropna()
        return f"{x.median():.0f} ({x.quantile(.25):.0f}--{x.quantile(.75):.0f})" if len(x) else ""

    def med_iqr1(x):
        x = x.dropna()
        return f"{x.median():.1f} ({x.quantile(.25):.1f}--{x.quantile(.75):.1f})" if len(x) else ""

    rows = {"n": [], "Age, median (IQR)": [], "Female, \\%": [], "Diabetes, \\%": [],
            "ACR (mg/g), median (IQR)": [], "Hemoglobin (g/dL), median (IQR)": []}
    for s_ in order:
        g = df[df["stage"] == s_]
        rows["n"].append(f"{len(g):,}".replace(",", "{,}"))
        rows["Age, median (IQR)"].append(med_iqr(g["age"]) if "age" in g else "")
        rows["Female, \\%"].append(f"{100 * g['female'].mean():.1f}" if "female" in g else "")
        rows["Diabetes, \\%"].append(f"{100 * g['diabetes'].mean():.1f}" if "diabetes" in g else "")
        rows["ACR (mg/g), median (IQR)"].append(med_iqr1(g["acr"]) if "acr" in g else "")
        rows["Hemoglobin (g/dL), median (IQR)"].append(med_iqr1(g["hemoglobin"]) if "hemoglobin" in g else "")
    block("Table baseline (columns: " + ", ".join(order) + ")",
          [f"{k} & " + " & ".join(v) + " \\\\" for k, v in rows.items()])

    # class mix per subgroup: explains kappa differences (age) and small-class noise
    mix = []
    for col in [c for c in ["sex", "age_group", "race"] if c in df.columns]:
        ct = pd.crosstab(df[col], df["stage"], normalize="index").mul(100).round(1)
        mix.append(f"% class mix (%) by {col}\n% " + ct.to_string().replace("\n", "\n% "))
    block("Class mix by subgroup (for the Discussion; not a table)", mix)
else:
    print(f"  (staging CSV {CSV} not found -> baseline table skipped)")

open("tables_generated.tex", "w", encoding="utf-8").write("\n".join(out))
print("Saved tables_generated.tex")