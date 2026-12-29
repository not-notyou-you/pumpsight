"""Build app/lookup.json from the training data. Run again after retraining:

    python notebooks/build_lookup.py
"""
import json
import pickle
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STATUS = {0: "non functional", 1: "functional", 2: "functional needs repair"}

values = pd.read_csv(ROOT / "data/training set values.csv", low_memory=False)
labels = pd.read_csv(ROOT / "data/training set labels.csv")
df = values.merge(labels, on="id")
df["installer"] = df["installer"].fillna("unknown")

districts = {}
for lga, g in df.groupby("lga"):
    districts[lga] = {
        "region": g["region"].mode()[0],
        "region_code": int(g["region_code"].mode()[0]),
        "basins": g["basin"].value_counts().index.tolist(),
        "gps_height": int(g["gps_height"].median()),
    }

# One real record per status that the model classifies correctly.
pre = pickle.loads((ROOT / "notebooks/preprocessor.pkl").read_bytes())
model = joblib.load(ROOT / "notebooks/random_forest_model.pkl")
clean = df[(df["construction_year"] > 0) & (df["gps_height"] > 0) & (df["installer"].str.len() > 2)]
clean = clean[clean["region_code"] == clean["lga"].map(lambda x: districts[x]["region_code"])]
sample = pd.concat(g.sample(300, random_state=1) for _, g in clean.groupby("status_group"))
X = sample[pre["used_columns"]].copy()
for col in pre["categorical_cols"]:
    X[col] = X[col].map(pre["label_mappings"][col]).fillna(-1).astype(int)
X[pre["numerical_cols"]] = pre["scaler"].transform(X[pre["numerical_cols"]])
proba = model.predict_proba(X)
examples = {}
for k, name in STATUS.items():
    score = pd.Series(proba[:, k], index=sample.index)[sample["status_group"] == name]
    row = sample.loc[(score - 0.85).abs().idxmin(), pre["used_columns"]]
    examples[name] = {c: (v.item() if hasattr(v, "item") else v) for c, v in row.items()}

out = {
    "districts": districts,
    "waterpoint_groups": df.groupby("waterpoint_type")["waterpoint_type_group"].first().to_dict(),
    "installers": df["installer"].value_counts().index.tolist(),
    "examples": examples,
}
(ROOT / "app/lookup.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
