"""Build app/index.html: put the trained models and results into the phone app template.
Usage: python src/export_app.py   (after the notebook or src/pipeline.py has run)"""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / "outputs/models.joblib"); summary = json.loads((ROOT / "outputs/summary.json").read_text())
NOMINAL = ["Mjob", "Fjob", "reason", "guardian"]

def prep_spec(prep):
    """List of model inputs: [attribute, mean, scale, category or None, ordered categories or None]"""
    out = []
    num, cols = prep.named_transformers_["num"], prep.transformers_[0][2]
    out += [[c, float(m), float(s), None] for c, m, s in zip(cols, num.mean_, num.scale_)]
    b, cols = prep.named_transformers_["bin"], prep.transformers_[1][2]
    out += [[c, float(m), float(s), str(cats[1])] for c, m, s, cats in zip(cols, b["scale"].mean_, b["scale"].scale_, b["map"].categories_)]
    n, cols = prep.named_transformers_["nom"], prep.transformers_[2][2]
    out += [[c, 0, 1, str(k)] for c, cats in zip(cols, n.categories_) for k in cats]
    return out

def trees(clf):
    """Flat arrays per tree, taken from SHAP's own reading of the model so both sides agree."""
    ens = shap.TreeExplainer(clf).model; out = []
    is_rf = clf.__class__.__name__.startswith("RandomForest")
    for i in range(ens.children_left.shape[0]):
        n = int(max(ens.children_left[i].max(), ens.children_right[i].max())) + 1
        v = ens.values[i][:n]; v = v[:, 1] if v.shape[1] > 1 else v[:, 0]
        out.append({"l": ens.children_left[i][:n].tolist(), "r": ens.children_right[i][:n].tolist(), "f": ens.features[i][:n].tolist(),
                    "t": [float(x) for x in ens.thresholds[i][:n]], "v": [float(x) for x in v], "w": [float(x) for x in ens.node_sample_weight[i][:n]]})
    return out, is_rf, float(np.ravel(ens.base_offset)[-1])

models = {}
for s, m in bundle["models"].items():
    t, is_rf, offset = trees(m.named_steps["clf"])
    models[s] = {"name": summary["best"][s], "kind": "rf" if is_rf else "xgb", "offset": offset, "threshold": bundle["thresholds"][s], "inputs": prep_spec(m.named_steps["prep"]), "trees": t}

df = pd.read_csv(ROOT / "data/student-por.csv", sep=";"); y = (df.G3 < 10).astype(int); X = df.drop(columns="G3")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)

def reference(s, rows):
    m = bundle["models"][s]; prep, clf = m.named_steps["prep"], m.named_steps["clf"]
    Z = pd.DataFrame(prep.transform(rows), columns=prep.get_feature_names_out()); e = shap.TreeExplainer(clf); v = e.shap_values(Z)
    v = v[:, :, 1] if np.ndim(v) == 3 else v
    owner = [i[0] for i in models[s]["inputs"]]; names = list(dict.fromkeys(owner))
    return m.predict_proba(rows)[:, 1].tolist(), [{n: float(r[[o == n for o in owner]].sum()) for n in names} for r in v]
cases = {"rows": json.loads(X_te.to_json(orient="records")), "actual": y_te.tolist()}
for s in models: cases[s] = dict(zip(["p", "shap"], reference(s, X_te)))
(ROOT / "outputs/app_test_cases.json").write_text(json.dumps(cases))

# Example students for the Class tab come from the public test set.
pick = [int(np.argsort(cases["B"]["p"])[k]) for k in (-1, -9, 75, 40, 5)]
data = {"models": models, "summary": {k: summary[k] for k in ("quality", "comparison", "alert", "importance", "rq1", "rq2")},
        "examples": [cases["rows"][k] for k in pick],
        # The 130 held-out test students with their real outcome, for the "Load test students" button.
        "test": {"rows": cases["rows"], "actual": cases["actual"], "g3": df.loc[X_te.index, "G3"].tolist()}, "typical": {c: (X_tr[c].mode()[0] if X_tr[c].dtype.kind not in "iuf" else int(X_tr[c].median())) for c in X}}
def slim(o):
    if isinstance(o, float): return float(f"{o:.9g}") if o != int(o) else int(o)
    if isinstance(o, dict): return {k: slim(v) for k, v in o.items()}
    return [slim(v) for v in o] if isinstance(o, list) else o
# thresholds, means and scales keep full precision; leaf values and weights are shortened
for m in models.values():
    for t in m["trees"]: t["v"], t["w"] = slim(t["v"]), slim(t["w"])
page = (ROOT / "app/template.html").read_text(encoding="utf8").replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
(ROOT / "app/index.html").write_text(page, encoding="utf8"); print("app/index.html", round(len(page) / 1024), "KB")
