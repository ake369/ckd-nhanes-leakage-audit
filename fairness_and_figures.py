"""
Subgroup fairness with bootstrap intervals + all manuscript figures
===================================================================
Run (from the folder that has results/ and the staging CSV):
    python fairness_and_figures.py nhanes_ckd_staging_new.csv

What it does
1. Re-creates the SAME out-of-fold predictions as ckd_staging_models.py for the
   random forest (same features, same splits: repeat 3 of the 3x5-fold CV, seed 42),
   so the numbers match your existing tables. A check against results/rq3_fairness.csv
   is printed.
2. Per-class recall and macro-recall by subgroup, with 95% participant-level bootstrap
   intervals (1000 resamples), plus bootstrap intervals for the largest group gap.
3. Saves figures (vector PDF) to figures/ and LaTeX table rows to results/.
Needs: pandas numpy scikit-learn matplotlib
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED, B = 42, 1000
R, FIG = "results", "figures"
os.makedirs(R, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
CSV = sys.argv[1] if len(sys.argv) > 1 else "nhanes_ckd_staging.csv"

# ----------------------------------------------------------------- style
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"      # first 3 slots, validated together
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "figure.dpi": 150,
})


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("  saved", path)


# ---------------------------------------------------------------- data
df = pd.read_csv(CSV)
df = df[df["stage"].notna()].reset_index(drop=True)
FEATURES = [c for c in ["hemoglobin", "serum_albumin", "bun", "uric_acid", "glucose",
                        "bmi", "hba1c", "acr", "diabetes"] if c in df.columns]
X = df[FEATURES].copy()
if "acr" in X:
    X["acr"] = np.log1p(X["acr"])
le = LabelEncoder()
y = le.fit_transform(df["stage"])
CLASSES = list(le.classes_)
C = len(CLASSES)
GROUPS = [c for c in ["sex", "age_group", "race"] if c in df.columns]
LABEL = {"sex": "Sex", "age_group": "Age (years)", "race": "Race/ethnicity"}


def pretty(g):
    g = str(g)
    return {"60+": "≥60", "18-39": "18–39", "40-59": "40–59"}.get(g, g)


def tex_group(g):
    g = str(g)
    return {"60+": r"$\geq$60", "18-39": "18--39", "40-59": "40--59"}.get(g, g)


# ------------------------------------- 1. reproduce out-of-fold predictions
print("== Out-of-fold predictions (random forest, repeat 3 of 3x5-fold CV) ==")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
splits = list(cv.split(X, y))[-5:]            # last repeat: same as 'oof' in the main script
pred = np.full(len(y), -1)
for tr, te in splits:
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                               ("sc", StandardScaler())]), FEATURES)])
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    p = Pipeline([("pre", pre), ("clf", rf)]).fit(X.iloc[tr], y[tr])
    pred[te] = p.predict(X.iloc[te])
assert (pred >= 0).all()
oof = pd.DataFrame({"y_true": le.inverse_transform(y), "y_pred": le.inverse_transform(pred)})
for g in GROUPS:
    oof[g] = df[g].values
oof.to_csv(f"{R}/oof_predictions.csv", index=False)
print("  overall macro-F1: %.3f" % f1_score(y, pred, average="macro"))

# --------------------------------------------- 2. subgroup metrics + bootstrap
def macro_recall_counts(sup, tp):
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = tp / sup                                   # (..., C), nan where class absent
    return rec, np.nanmean(rec, axis=-1)


codes, levels = {}, {}
for g in GROUPS:
    cat = pd.Categorical(df[g])
    codes[g], levels[g] = cat.codes.astype(int), list(cat.categories)

rng = np.random.default_rng(SEED)
N = len(y)
point_rows, boot = [], {g: {"macro": [], "cls": []} for g in GROUPS}
for g in GROUPS:                                          # point estimates
    G = len(levels[g])
    key = codes[g] * C + y
    sup = np.bincount(key, minlength=G * C).reshape(G, C)
    tp = np.bincount(key[pred == y], minlength=G * C).reshape(G, C)
    rec, mac = macro_recall_counts(sup, tp)
    for i, lev in enumerate(levels[g]):
        idx = np.where(codes[g] == i)[0]
        point_rows.append({
            "attribute": g, "group": lev, "n": len(idx), "macro_recall": mac[i],
            "macro_f1": f1_score(y[idx], pred[idx], average="macro"),
            "weighted_kappa": cohen_kappa_score(y[idx], pred[idx], weights="quadratic"),
            **{f"recall_{c}": rec[i, k] for k, c in enumerate(CLASSES)},
            **{f"support_{c}": int(sup[i, k]) for k, c in enumerate(CLASSES)}})
pt = pd.DataFrame(point_rows)

print(f"== Bootstrap ({B} resamples of participants) ==")
for b in range(B):
    idx = rng.integers(0, N, N)
    yy, pp = y[idx], pred[idx]
    hit = pp == yy
    for g in GROUPS:
        G = len(levels[g])
        key = codes[g][idx] * C + yy
        sup = np.bincount(key, minlength=G * C).reshape(G, C)
        tp = np.bincount(key[hit], minlength=G * C).reshape(G, C)
        rec, mac = macro_recall_counts(sup, tp)
        boot[g]["macro"].append(mac)
        boot[g]["cls"].append(rec)

ci_rows, gap_rows = [], []
for g in GROUPS:
    M = np.array(boot[g]["macro"])                       # (B, G)
    K = np.array(boot[g]["cls"])                         # (B, G, C)
    for i, lev in enumerate(levels[g]):
        lo, hi = np.nanpercentile(M[:, i], [2.5, 97.5])
        row = {"attribute": g, "group": lev, "macro_recall_lo": lo, "macro_recall_hi": hi}
        for k, c in enumerate(CLASSES):
            a = K[:, i, k]
            row[f"recall_{c}_lo"], row[f"recall_{c}_hi"] = (
                np.nanpercentile(a, [2.5, 97.5]) if np.isfinite(a).sum() > 50 else (np.nan, np.nan))
        ci_rows.append(row)
    gaps = np.nanmax(M, axis=1) - np.nanmin(M, axis=1)
    p = pt[pt.attribute == g]["macro_recall"]
    gap_rows.append({"attribute": g, "gap": p.max() - p.min(),
                     "gap_lo": np.percentile(gaps, 2.5), "gap_hi": np.percentile(gaps, 97.5)})
res = pt.merge(pd.DataFrame(ci_rows), on=["attribute", "group"])
gap = pd.DataFrame(gap_rows)
res.round(4).to_csv(f"{R}/fairness_ci.csv", index=False)
gap.round(4).to_csv(f"{R}/fairness_gaps_ci.csv", index=False)
print(gap.round(3).to_string(index=False))
print("\nNote: a gap interval that is far above 0 is expected even with no bias, because the "
      "maximum minus the minimum of noisy estimates is always positive. Read the gap together "
      "with the per-group intervals.")

# check against the earlier table
chk = f"{R}/rq3_fairness.csv"
if os.path.exists(chk):
    old = pd.read_csv(chk).merge(pt[["attribute", "group", "macro_recall"]],
                                 on=["attribute", "group"], suffixes=("_old", "_new"))
    print("\nCheck vs rq3_fairness.csv: max |diff| in macro-recall = %.4f"
          % (old.macro_recall_old - old.macro_recall_new).abs().max())

# ------------------------------------------------------- LaTeX rows
lines = ["% ===== Table fairness with 95% bootstrap intervals =====",
         "% Attribute & Group & n & Macro-recall [95% CI] & Macro-F1 & Weighted kappa"]
prev = None
for g in GROUPS:
    for r in res[res.attribute == g].itertuples():
        a = LABEL[g] if g != prev else ""
        prev = g
        lines.append(f"{a} & {tex_group(r.group)} & {r.n:,} & {r.macro_recall:.3f} "
                     f"[{r.macro_recall_lo:.3f}--{r.macro_recall_hi:.3f}] & {r.macro_f1:.3f} "
                     f"& {r.weighted_kappa:.3f} \\\\".replace(f"{r.n:,}", f"{r.n:,}".replace(",", "{,}")))
    lines.append("\\midrule")
lines += ["", "% ===== Table per-class recall (support) =====",
          "% Attribute & Group & " + " & ".join(c.replace("-", "--") for c in CLASSES)]
prev = None
for g in GROUPS:
    for _, rr in res[res.attribute == g].iterrows():
        a = LABEL[g] if g != prev else ""
        prev = g
        cells = []
        for c in CLASSES:
            v, s = rr[f"recall_{c}"], rr[f"support_{c}"]
            cells.append("--" if not np.isfinite(v) else f"{v:.2f} ({int(s):,})".replace(",", "{,}"))
        lines.append(f"{a} & {tex_group(rr['group'])} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
lines += ["", "% ===== Table gaps =====", "% Attribute & Largest macro-recall gap [95% bootstrap interval]"]
for r in gap.itertuples():
    lines.append(f"{LABEL[r.attribute]} & {r.gap:.3f} [{r.gap_lo:.3f}--{r.gap_hi:.3f}] \\\\")
open(f"{R}/fairness_rows.tex", "w", encoding="utf-8").write("\n".join(lines))
print(f"\nSaved {R}/fairness_rows.tex and fairness_ci.csv")

# ================================================================ FIGURES
print("\n== Figures ==")

# ---- Fig 2: class distribution
cnt = pd.Series(y).map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES)
fig, ax = plt.subplots(figsize=(3.6, 2.4))
bars = ax.bar(CLASSES, cnt.values, width=0.6, color=BLUE)
for b_, v in zip(bars, cnt.values):
    ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:,}\n({100 * v / cnt.sum():.1f}%)",
            ha="center", va="bottom", fontsize=7, color=INK2)
ax.set_ylabel("Participants")
ax.set_xlabel("eGFR-derived class")
ax.set_ylim(0, cnt.max() * 1.22)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
clean(ax)
save(fig, "fig2_class_distribution.pdf")

# ---- Fig 3: row-normalised confusion matrix
cm = np.zeros((C, C), dtype=int)
np.add.at(cm, (y, pred), 1)
cmn = cm / cm.sum(1, keepdims=True)
cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#2a78d6", "#123f7a"])
fig, ax = plt.subplots(figsize=(3.7, 3.3))
im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
for i in range(C):
    for j in range(C):
        ax.text(j, i, f"{100 * cmn[i, j]:.0f}%\n(n={cm[i, j]:,})", ha="center", va="center",
                fontsize=7, color="white" if cmn[i, j] > 0.5 else INK)
ax.set_xticks(range(C), CLASSES)
ax.set_yticks(range(C), CLASSES)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Share of true class", fontsize=7.5)
cb.outline.set_visible(False)
save(fig, "fig3_confusion_matrix.pdf")
np.savetxt(f"{R}/confusion_matrix_counts.csv", cm, fmt="%d", delimiter=",",
           header=",".join(CLASSES), comments="")

# ---- Fig 4: leakage audit
f = f"{R}/rq0_leakage_audit.csv"
if os.path.exists(f):
    a = pd.read_csv(f)
    a["set"] = a["inputs"].str[0]
    names = {"logreg": "Logistic regression", "rf": "Random forest", "lgbm": "LightGBM"}
    models = [m for m in ["logreg", "rf", "lgbm"] if m in set(a.model)]
    cols = [BLUE, ORANGE, AQUA]
    xl = ["A: routine markers\nonly (leakage-free)", "B: A + age, sex\n(no creatinine)",
          "C: B + creatinine\n(label-defining)"]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    w = 0.26
    for k, m in enumerate(models):
        v = a[a.model == m].set_index("set").loc[["A", "B", "C"], "macro_f1"].values
        xs = np.arange(3) + (k - (len(models) - 1) / 2) * (w + 0.02)
        bs = ax.bar(xs, v, width=w, color=cols[k], label=names[m])
        for x_, v_ in zip(xs, v):
            ax.text(x_, v_ + 0.012, f"{v_:.2f}", ha="center", va="bottom", fontsize=6.8, color=INK2)
    ax.set_xticks(range(3), xl)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    clean(ax)
    save(fig, "fig4_leakage_audit.pdf")

# ---- Fig 5: SHAP importance
f = f"{R}/rq2_importance.csv"
if os.path.exists(f):
    d = pd.read_csv(f).sort_values("mean_importance")
    nice = {"bun": "Blood urea nitrogen", "uric_acid": "Uric acid", "hemoglobin": "Hemoglobin",
            "acr": "Albumin-creatinine ratio", "hba1c": "HbA1c", "serum_albumin": "Serum albumin",
            "bmi": "Body mass index", "glucose": "Glucose", "diabetes": "Diabetes"}
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.barh([nice.get(x, x) for x in d.feature], d.mean_importance, xerr=d.sd, height=0.6,
            color=BLUE, error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=2))
    for yv, (v, s) in enumerate(zip(d.mean_importance, d.sd)):
        ax.text(v + s + 0.002, yv, f"{v:.3f}", va="center", fontsize=7, color=INK2)
    ax.set_xlabel("Mean |SHAP| (averaged over classes; bars show SD over 15 folds)")
    ax.set_xlim(0, d.mean_importance.max() * 1.18)
    clean(ax, "x")
    save(fig, "fig5_shap_importance.pdf")

# ---- Fig 6: subgroup macro-recall with bootstrap intervals
rows = []
for g in GROUPS:
    rows.append(("hdr", LABEL[g], None))
    for r in res[res.attribute == g].itertuples():
        rows.append(("row", f"{pretty(r.group)}  (n={r.n:,})", r))
fig, ax = plt.subplots(figsize=(5.0, 0.23 * len(rows) + 0.7))
overall = (np.nanmean([(pred[y == k] == k).mean() for k in range(C)]))
for i, (kind, lab, r) in enumerate(rows):
    yv = len(rows) - 1 - i
    if kind == "hdr":
        ax.text(-0.02, yv, lab, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=7.8, fontweight="bold", color=INK)
        continue
    ax.plot([r.macro_recall_lo, r.macro_recall_hi], [yv, yv], color=BLUE, lw=1.4, solid_capstyle="round")
    ax.plot(r.macro_recall, yv, "o", ms=5.5, color=BLUE, mec="white", mew=1.0)
    ax.text(-0.02, yv, lab, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=7.2, color=INK2)
ax.axvline(overall, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(overall, len(rows) - 0.35, f"overall {overall:.3f}", ha="center", va="bottom",
        fontsize=7, color=INK2)
ax.set_yticks([])
ax.set_ylim(-0.7, len(rows) - 0.2)
ax.set_xlabel("Macro-recall (95% bootstrap interval)")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
save(fig, "fig6_subgroup_recall.pdf")

# ---- Fig 7: missingness
f = f"{R}/rq4_missingness.csv"
if os.path.exists(f):
    m = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(3.9, 2.6))
    for imp, col, lab in [("median", BLUE, "Median imputation"), ("knn", ORANGE, "KNN imputation")]:
        s = m[m.imputer == imp].sort_values("extra_missing")
        x = s.extra_missing * 100
        ax.fill_between(x, s.macro_f1 - s.sd, s.macro_f1 + s.sd, color=col, alpha=0.15, lw=0)
        ax.plot(x, s.macro_f1, "-o", color=col, lw=1.6, ms=4.5, mec="white", mew=0.8, label=lab)
    ax.set_xlabel("Additional missing values (%)")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.legend(frameon=False, loc="lower left")
    clean(ax)
    save(fig, "fig7_missingness.pdf")

print("\nDone. Figures in ./figures/, tables in ./results/")
