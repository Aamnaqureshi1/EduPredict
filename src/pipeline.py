# %% [markdown]
# # EduPredict: early identification of academically at-risk students
# **Course:** Data Science · **Submitted to:** Sir Fiaz Gul
# **Group:** Aamna Qureshi (FA23-BCS-002), Hira Khurshid (FA23-BCS-038)
#
# This notebook runs the six stages of the proposal: data acquisition, cleaning and EDA, feature
# engineering, model training, tuning and evaluation, and SHAP explainability.
# The positive class (1) is **At-Risk** (G3 < 10) throughout.

# %%
# On Google Colab, run this line first:
# !pip install -q xgboost imbalanced-learn shap seaborn
import io, json, os, urllib.request, warnings, zipfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score, cross_validate, train_test_split)
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
JOBS = max(1, (os.cpu_count() or 2) - 1)
ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
if not (ROOT / "data").exists():
    ROOT = Path.cwd()
OUT, FIG = ROOT / "outputs", ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True); (ROOT / "data").mkdir(exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
sns.set_theme(style="whitegrid", rc={"grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2",
              "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
def save(name):
    plt.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.show(); plt.close("all")

# %% [markdown]
# ## 1. Data acquisition
# UCI Student Performance, Portuguese course (`student-por.csv`). If the file is missing it is
# downloaded from the UCI repository.

# %%
CSV = ROOT / "data" / "student-por.csv"
if not CSV.exists():
    raw = urllib.request.urlopen("https://archive.ics.uci.edu/static/public/320/student+performance.zip").read()
    outer = zipfile.ZipFile(io.BytesIO(raw))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    CSV.write_bytes(inner.read("student-por.csv"))
df = pd.read_csv(CSV, sep=";")
assert df.shape == (649, 33)
df.head()

# %%
DESC = dict(school="Student's school (GP or MS)", sex="Sex (F or M)", age="Age in years", address="Home address: urban (U) or rural (R)",
  famsize="Family size: 3 or fewer (LE3), more than 3 (GT3)", Pstatus="Parents living together (T) or apart (A)",
  Medu="Mother's education, 0 none to 4 higher", Fedu="Father's education, 0 none to 4 higher", Mjob="Mother's job", Fjob="Father's job",
  reason="Reason for choosing the school", guardian="Student's guardian", traveltime="Home to school travel time, 1 (<15 min) to 4 (>1 h)",
  studytime="Weekly study time, 1 (<2 h) to 4 (>10 h)", failures="Past class failures, 0 to 3", schoolsup="Extra school support",
  famsup="Family educational support", paid="Extra paid classes", activities="Extra-curricular activities", nursery="Attended nursery school",
  higher="Wants higher education", internet="Internet access at home", romantic="In a romantic relationship",
  famrel="Family relationship quality, 1 to 5", freetime="Free time after school, 1 to 5", goout="Going out with friends, 1 to 5",
  Dalc="Workday alcohol consumption, 1 to 5", Walc="Weekend alcohol consumption, 1 to 5", health="Current health, 1 to 5",
  absences="Number of school absences", G1="First period grade, 0 to 20", G2="Second period grade, 0 to 20", G3="Final grade, 0 to 20 (target source)")
dictionary = pd.DataFrame({"description": pd.Series(DESC), "type": df.dtypes.astype(str), "unique": df.nunique(),
    "missing": df.isna().sum(), "values": [", ".join(map(str, sorted(df[c].unique()))) if df[c].nunique() < 8 else f"{df[c].min()} to {df[c].max()}" for c in df]})
dictionary.to_csv(OUT / "data_dictionary.csv", index_label="attribute")
dictionary

# %% [markdown]
# ## 2. Cleaning and exploratory data analysis

# %%
df["at_risk"] = (df["G3"] < 10).astype(int)
quality = {"rows": len(df), "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
           "at_risk": int(df.at_risk.sum()), "at_risk_rate": float(df.at_risk.mean()), "G3_zero": int((df.G3 == 0).sum()),
           "absences_outliers": int((df.absences > df.absences.quantile(.75) + 1.5 * (df.absences.quantile(.75) - df.absences.quantile(.25))).sum())}
quality

# %% [markdown]
# There is nothing to impute or drop. High absence counts are genuine records, so they are kept.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[2, 1])
sns.histplot(df, x="G3", bins=np.arange(-.5, 21), hue="at_risk", palette=[BLUE, ORANGE], multiple="stack", legend=False, ax=ax[0], alpha=1)
ax[0].axvline(9.5, color="#666", ls="--", lw=1); ax[0].text(9.2, ax[0].get_ylim()[1]*.93, "pass mark 10", ha="right", color="#666")
ax[0].set(title="Final grade distribution", xlabel="G3", ylabel="Students")
n = df.at_risk.value_counts().sort_index()
b = ax[1].bar(["Pass", "At-Risk"], n, color=[BLUE, ORANGE], width=.55); ax[1].bar_label(b, [f"{v} ({v/len(df):.0%})" for v in n])
ax[1].margins(y=.12); ax[1].set(title="Class balance", ylabel="Students"); plt.tight_layout(); save("01_target")

# %%
num = df.select_dtypes("number").drop(columns="at_risk")
plt.figure(figsize=(10, 8))
sns.heatmap(num.corr(method="spearman"), mask=np.triu(np.ones((num.shape[1],) * 2)), cmap=sns.diverging_palette(250, 15, as_cmap=True),
            center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"shrink": .6})
plt.title("Spearman correlation of numeric attributes"); save("02_correlation")

# %%
fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey=True)
for ax, c in zip(axes.flat, ["failures", "higher", "studytime", "schoolsup", "Dalc", "goout", "Medu", "school"]):
    g = df.groupby(c).at_risk.agg(["mean", "size"])
    ax.bar([f"{k}\nn={n}" for k, n in g["size"].items()], g["mean"] * 100, color=BLUE, width=.6); ax.tick_params(axis="x", labelsize=8.5)
    ax.axhline(df.at_risk.mean() * 100, color=ORANGE, lw=1.5)
    ax.set(title=c, xlabel="")
for a in axes[:, 0]: a.set_ylabel("At-risk %")
fig.suptitle("At-risk rate by attribute (orange line = overall rate)"); plt.tight_layout(); save("03_risk_by_attribute")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
sns.boxplot(df, x="at_risk", y="absences", hue="at_risk", palette=[BLUE, ORANGE], legend=False, width=.5, ax=ax[0])
ax[0].set_xticks([0, 1], ["Pass", "At-Risk"]); ax[0].set(xlabel="", title="Absences by outcome")
ax[1].scatter(df.G2 + np.random.default_rng(0).uniform(-.25, .25, len(df)), df.G3, s=14, alpha=.5, color=BLUE)
ax[1].set(title=f"G2 against G3 (r = {df.G2.corr(df.G3):.2f}): the leakage risk", xlabel="G2 (jittered)", ylabel="G3"); plt.tight_layout(); save("04_absences_leakage")

# %% [markdown]
# ## 3. Feature engineering
# * Ordinal and numeric attributes: standardised.
# * Two-level attributes: mapped to 0/1, then standardised.
# * Nominal attributes: one-hot encoded.
#
# **Scenario A** uses G1 and G2. **Scenario B** drops them, so it works before any grade exists.
# The 80/20 stratified split is the same for both. Encoders are fitted inside each fold.

# %%
NOMINAL = ["Mjob", "Fjob", "reason", "guardian"]
BINARY = {"school": ["GP", "MS"], "sex": ["F", "M"], "address": ["R", "U"], "famsize": ["LE3", "GT3"], "Pstatus": ["A", "T"],
          **{c: ["no", "yes"] for c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]}}
NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
SCENARIOS = {"A": NUMERIC + ["G1", "G2"], "B": NUMERIC}

def preprocessor(numeric):
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("bin", Pipeline([("map", OrdinalEncoder(categories=list(BINARY.values()))), ("scale", StandardScaler())]), list(BINARY)),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL)], verbose_feature_names_out=False)

X, y = df.drop(columns=["G3", "at_risk"]), df["at_risk"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
print(len(X_tr), "train,", len(X_te), "test;", y_tr.sum(), "and", y_te.sum(), "at risk")

# %% [markdown]
# ## 4. Model training and tuning
# `GridSearchCV` over 5-fold stratified CV, refitted on F1. The grid also chooses how to handle
# imbalance: class weights **or** SMOTE. SMOTE is a pipeline step, so it only ever sees training folds.

# %%
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc"}
ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
smote = SMOTE(random_state=SEED)
def imbalance(weight_name, weighted, neutral, params):
    return [{"smote": ["passthrough"], f"clf__{weight_name}": [weighted], **params}, {"smote": [smote], f"clf__{weight_name}": [neutral], **params}]
MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED),
        imbalance("class_weight", "balanced", None, {"clf__C": [.003, .01, .03, .1, .3, 1, 10]})),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
        imbalance("class_weight", "balanced", None, {"clf__n_estimators": [150, 300], "clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [2, 5]})),
    "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", subsample=.8, colsample_bytree=.8),
        imbalance("scale_pos_weight", ratio, 1, {"clf__n_estimators": [100, 250], "clf__max_depth": [2, 3, 4], "clf__learning_rate": [.03, .1], "clf__reg_lambda": [1, 5]}))}
fitted, cv_rows = {}, []
for s, numeric in SCENARIOS.items():
    for name, (clf, grid) in MODELS.items():
        gs = GridSearchCV(Pipeline([("prep", preprocessor(numeric)), ("smote", "passthrough"), ("clf", clf)]), grid,
                          scoring=SCORING, refit="f1", cv=CV, n_jobs=JOBS).fit(X_tr, y_tr)
        fitted[s, name] = gs.best_estimator_; r, i = gs.cv_results_, gs.best_index_
        best = {k.replace("clf__", ""): (round(v, 3) if isinstance(v, float) else v) for k, v in gs.best_params_.items() if k != "smote"}
        cv_rows.append({"scenario": s, "model": name, **{f"cv_{m}": r[f"mean_test_{m}"][i] for m in SCORING}, **{f"cv_{m}_sd": r[f"std_test_{m}"][i] for m in SCORING},
                        "imbalance": "class weights" if gs.best_params_["smote"] == "passthrough" else "SMOTE", "best_params": json.dumps(best)})
cv_table = pd.DataFrame(cv_rows)
cv_table.round(3)

# %% [markdown]
# ### Choosing the model and the alert threshold
# Selection uses cross-validated F1 only. Because a missed at-risk student costs more than a false
# alarm, the alert threshold maximises **F2** (recall weighted above precision) on out-of-fold
# training predictions. The test set plays no part in either choice.

# %%
best = {s: cv_table[cv_table.scenario == s].sort_values("cv_f1").model.iloc[-1] for s in SCENARIOS}
thresholds = {}
for s in SCENARIOS:
    p = cross_val_predict(fitted[s, best[s]], X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=JOBS)[:, 1]
    grid = np.arange(.01, .951, .01); thresholds[s] = round(float(grid[np.argmax([fbeta_score(y_tr, p >= t, beta=2) for t in grid])]), 2)
print(best, thresholds)

# %% [markdown]
# ## 5. Final evaluation on the held-out test set
# This is the only place the test set is used.

# %%
def metrics(y_true, p, t):
    yhat = p >= t; tn, fp, fn, tp = confusion_matrix(y_true, yhat).ravel()
    return dict(threshold=t, accuracy=accuracy_score(y_true, yhat), precision=precision_score(y_true, yhat, zero_division=0), recall=recall_score(y_true, yhat),
                f1=f1_score(y_true, yhat), roc_auc=roc_auc_score(y_true, p), pr_auc=average_precision_score(y_true, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
proba = {k: m.predict_proba(X_te)[:, 1] for k, m in fitted.items()}
test_table = pd.DataFrame([{"scenario": s, "model": m, **metrics(y_te, p, .5)} for (s, m), p in proba.items()])
alert_table = pd.DataFrame([{"scenario": s, "model": best[s], **metrics(y_te, proba[s, best[s]], thresholds[s])} for s in SCENARIOS])
comparison = cv_table.merge(test_table, on=["scenario", "model"]); comparison.to_csv(OUT / "model_comparison.csv", index=False)
alert_table.to_csv(OUT / "alert_threshold_results.csv", index=False)
display(test_table.round(3)) if "display" in globals() else print(test_table.round(3).to_string())
alert_table.round(3)

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for row, s in zip(axes, SCENARIOS):
    for (name, c) in zip(MODELS, [BLUE, ORANGE, AQUA]):
        RocCurveDisplay.from_predictions(y_te, proba[s, name], name=name, ax=row[0], curve_kwargs={"color": c, "lw": 2})
        PrecisionRecallDisplay.from_predictions(y_te, proba[s, name], name=name, ax=row[1], color=c, lw=2)
    row[0].plot([0, 1], [0, 1], ls="--", lw=1, color="#999"); row[0].set_title(f"Scenario {s}: ROC"); row[1].set_title(f"Scenario {s}: precision-recall")
    for a in row: a.legend(fontsize=8); a.set(xlabel=a.get_xlabel().split(" (")[0], ylabel=a.get_ylabel().split(" (")[0])
plt.tight_layout(); save("05_roc_pr")

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, s in zip(axes, SCENARIOS):
    ConfusionMatrixDisplay.from_predictions(y_te, proba[s, best[s]] >= thresholds[s], display_labels=["Pass", "At-Risk"], cmap="Blues", colorbar=False, ax=ax)
    ax.grid(False); ax.set_title(f"Scenario {s}: {best[s]}\nalert threshold {thresholds[s]}")
plt.tight_layout(); save("06_confusion")

# %% [markdown]
# ### RQ1 and RQ2
# RQ2 compares models over 10×5 repeated CV on the training set, using the Nadeau-Bengio corrected
# t-test (ordinary t-tests are over-confident because CV folds overlap). RQ1 repeats scenario B
# without `failures`, the only remaining attribute that records past academic results.

# %%
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
scores = {k: cross_validate(m, X_tr, y_tr, cv=rcv, scoring={"f1": "f1", "roc_auc": "roc_auc"}, n_jobs=JOBS) for k, m in fitted.items()}
def corrected_t(a, b, frac=.25):
    d = a - b; t = d.mean() / np.sqrt((1 / len(d) + frac) * d.var(ddof=1)); return d.mean(), 2 * stats.t.sf(abs(t), len(d) - 1)
rq2 = pd.DataFrame([{"scenario": s, "ensemble": m, "metric": k, "gain_over_LR": (r := corrected_t(scores[s, m][f"test_{k}"], scores[s, "Logistic Regression"][f"test_{k}"]))[0], "p_value": r[1]}
                    for s in SCENARIOS for m in ["Random Forest", "XGBoost"] for k in ["f1", "roc_auc"]])
rq2.to_csv(OUT / "rq2_significance.csv", index=False)
nofail = clone(fitted["B", best["B"]]).set_params(prep=preprocessor([c for c in NUMERIC if c != "failures"]))
rq1 = {"B_auc": float(scores["B", best["B"]]["test_roc_auc"].mean()), "B_f1": float(scores["B", best["B"]]["test_f1"].mean()),
       "B_no_failures_auc": float(cross_val_score(nofail, X_tr, y_tr, cv=rcv, scoring="roc_auc", n_jobs=JOBS).mean()),
       "B_no_failures_f1": float(cross_val_score(nofail, X_tr, y_tr, cv=rcv, scoring="f1", n_jobs=JOBS).mean())}
print(rq1)
rq2.round(4)

# %% [markdown]
# ## 6. Explainability with SHAP
# One-hot columns of the same attribute are summed, which keeps SHAP values additive and gives one
# value per original attribute. Scenario A (XGBoost) values are in log-odds; scenario B (Random Forest)
# values are in score units. Grey dots are unordered categories.

# %%
def explain(model, X_bg, X_ex):
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    cols = list(prep.get_feature_names_out()); Z = pd.DataFrame(prep.transform(X_ex), columns=cols)
    if isinstance(clf, LogisticRegression):
        bg = prep.transform(X_bg); values = (Z.to_numpy() - bg.mean(0)) * clf.coef_[0]; base = float(clf.intercept_[0] + bg.mean(0) @ clf.coef_[0])
        ref = shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg))).shap_values(Z.to_numpy()); assert np.allclose(ref, values, atol=1e-6)
    else:
        e = shap.TreeExplainer(clf); values, base = e.shap_values(Z), e.expected_value
        if np.ndim(values) == 3: values, base = values[:, :, 1], base[1]
        base = float(np.ravel(base)[0])
    owner = [next((n for n in NOMINAL if c.startswith(n + "_")), c) for c in cols]
    names = list(dict.fromkeys(owner)); agg = np.column_stack([values[:, [o == n for o in owner]].sum(1) for n in names])
    shown = X_ex[names].copy()
    for c, cats in BINARY.items(): shown[c] = shown[c].map({v: i for i, v in enumerate(cats)})
    shown[NOMINAL] = np.nan  # unordered categories have no low-to-high colour, so they are drawn in grey
    return shap.Explanation(agg, np.full(len(agg), base), shown.to_numpy(float), feature_names=names)

importance = {}
for s in SCENARIOS:
    ex = explain(fitted[s, best[s]], X_tr, X_te)
    importance[s] = pd.Series(np.abs(ex.values).mean(0), ex.feature_names).sort_values(ascending=False)
    shap.plots.beeswarm(ex, max_display=12, show=False); plt.title(f"Scenario {s} ({best[s]}): SHAP summary"); save(f"07_shap_summary_{s}")
    i = int(np.argmax(proba[s, best[s]])); j = int(np.argmin(proba[s, best[s]]))
    for who, k in [("highest_risk", i), ("lowest_risk", j)]:
        shown = X_te.iloc[k][ex.feature_names].to_numpy(dtype=object)
        shap.force_plot(ex.base_values[k], ex.values[k].round(3), shown, feature_names=ex.feature_names, matplotlib=True, show=False, figsize=(18, 3.6), contribution_threshold=.06)
        plt.gca().grid(False)
        save(f"08_force_{s}_{who}")
pd.DataFrame(importance).sort_values("B", ascending=False).to_csv(OUT / "shap_importance.csv", index_label="feature")
pd.DataFrame(importance).sort_values("B", ascending=False).round(3)

# %% [markdown]
# ## Export
# The selected models are written out so the phone app can run the same predictions offline.

# %%
import joblib
joblib.dump({"models": {s: fitted[s, best[s]] for s in SCENARIOS}, "thresholds": thresholds}, OUT / "models.joblib")
summary = {"quality": quality, "best": best, "thresholds": thresholds, "rq1": rq1, "rq2": rq2.to_dict("records"), "comparison": comparison.to_dict("records"),
           "alert": alert_table.to_dict("records"), "importance": {s: v.to_dict() for s, v in importance.items()}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print("Saved to", OUT.name)
