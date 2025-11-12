import pandas as pd
import numpy as np
import shap
import joblib
import os
from ml.recommenders_xgb import load_xgb_model
from ml.utils import load_dataframe

MODEL_PATH = "./models/xgb_model.pkl"
DATA_PATH = "./data/train_df.parquet"
OUT_PATH = "./models/category_shap_profiles.pkl"

# === Load model and data ===
print("[INFO] Loading model and data...")
model, features, explainer = load_xgb_model(MODEL_PATH)
df = load_dataframe(DATA_PATH)

# === Prepare data ===
df = df[[c for c in df.columns if c in features or c == "categoryName"]].copy()
categories = df["categoryName"].unique()
print(f"[INFO] Found {len(categories)} categories")

category_profiles = {}

# === Compute SHAP averages per category ===
for cat in categories:
    subset = df[df["categoryName"] == cat]
    if len(subset) < 5:
        continue  # skip tiny categories
    
    try:
        shap_values = explainer(subset[features])
        shap_abs = np.abs(shap_values.values)
        mean_importance = shap_abs.mean(axis=0)
        imp_series = pd.Series(mean_importance, index=features).sort_values(ascending=False)
        
        top_attrs = [f for f in imp_series.index if f.startswith("additionalInfo/")][:30]
        category_profiles[cat.lower()] = top_attrs
        print(f"  ✓ {cat}: {len(top_attrs)} attributes")
    except Exception as e:
        print(f" !!! Skipped {cat}: {e}")

# === Save ===
joblib.dump(category_profiles, OUT_PATH)
print(f"[DONE] Saved profiles to {OUT_PATH}")
