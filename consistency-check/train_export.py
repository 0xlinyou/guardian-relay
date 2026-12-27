"""Train LGBM (baseline口径) + Platt calibration, export trees to JSON for JS inference,
sample 100 rows, write Python reference predictions."""
import json, numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

DATA = "../../hidden_files/data/train/train.csv"
CAT = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize",
       "FurLength","Vaccinated","Dewormed","Sterilized","Health","State"]

def features(df):
    d = df.copy()
    for c in CAT + ["Age","Quantity","Fee","VideoAmt","PhotoAmt","AdoptionSpeed"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    desc = d["Description"].astype(str)
    d["logAge"] = np.log1p(d["Age"].clip(lower=0))
    d["logFee"] = np.log1p(d["Fee"].clip(lower=0))
    d["descWords"] = desc.str.split().str.len().fillna(0)
    d["descChars"] = desc.str.len()
    d["hasName"] = (d["Name"].astype(str).str.strip() != "").astype(int)
    num = ["Age","logAge","Quantity","Fee","logFee","VideoAmt","PhotoAmt","descWords","descChars","hasName"]
    return d[CAT + num], num

df = pd.read_csv(DATA, keep_default_na=False)
X, NUM = features(df)
y = (pd.to_numeric(df["AdoptionSpeed"]) >= 3).astype(int).values
groups = df["RescuerID"].astype(str).values
params = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=40,
              subsample=0.9, colsample_bytree=0.9, random_state=42, verbose=-1)

# OOF raw scores for Platt calibration (grouped, same口径 as baseline)
oof = np.zeros(len(df))
cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
for tr, va in cv.split(X, y, groups):
    m = LGBMClassifier(**params).fit(X.iloc[tr], y[tr], categorical_feature=CAT)
    oof[va] = m.predict_proba(X.iloc[va])[:, 1]
eps = 1e-6
logit = np.log(np.clip(oof, eps, 1-eps) / (1 - np.clip(oof, eps, 1-eps))).reshape(-1, 1)
platt = LogisticRegression(C=1e6, solver="lbfgs").fit(logit, y)
a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
cal = 1 / (1 + np.exp(-(a * logit.ravel() + b)))
print(f"OOF AUC raw={roc_auc_score(y,oof):.4f} Brier raw={brier_score_loss(y,oof):.4f} "
      f"cal={brier_score_loss(y,cal):.4f} Platt a={a:.6f} b={b:.6f}")

# Final model on all data
model = LGBMClassifier(**params).fit(X, y, categorical_feature=CAT)
dump = model.booster_.dump_model()
# inspect split types
types = {}
def walk(n):
    if "leaf_value" in n: return
    types[n.get("decision_type")] = types.get(n.get("decision_type"), 0) + 1
    walk(n["left_child"]); walk(n["right_child"])
for t in dump["tree_info"]: walk(t["tree_structure"])
print("split decision types:", types, "trees:", len(dump["tree_info"]))

def slim(n):
    if "leaf_value" in n: return {"leaf": n["leaf_value"]}
    return {"f": n["split_feature"], "thr": n["threshold"], "dt": n["decision_type"],
            "dl": bool(n.get("default_left", True)), "mt": n.get("missing_type", "None"),
            "l": slim(n["left_child"]), "r": slim(n["right_child"])}

export = {"features": CAT + NUM, "categorical": CAT, "platt": {"a": a, "b": b},
          "trees": [slim(t["tree_structure"]) for t in dump["tree_info"]]}
with open("model.json", "w") as f: json.dump(export, f)
import os; print("model.json MB", round(os.path.getsize("model.json")/1e6, 2))

# 100 samples: stratified by y, seed 42
rng = np.random.default_rng(42)
idx = np.concatenate([rng.choice(np.where(y == c)[0], 50, replace=False) for c in (0, 1)])
rng.shuffle(idx)
samples = X.iloc[idx].copy()
raw = model.predict_proba(samples)[:, 1]
lg = np.log(np.clip(raw, eps, 1-eps) / (1 - np.clip(raw, eps, 1-eps)))
ref = 1 / (1 + np.exp(-(a * lg + b)))
out = {"samples": samples.values.tolist(), "y": y[idx].tolist(),
       "python_raw": raw.tolist(), "python_calibrated": ref.tolist()}
with open("samples100.json", "w") as f: json.dump(out, f)
print("samples", len(idx), "pos", int(y[idx].sum()))
