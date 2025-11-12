# ml/recommenders_xgb.py
"""
XGBoost + SHAP attribute recommender
====================================

- Uses XGBoost regression to predict log(review counts) from binary attributes & GPS coords.
- Uses SHAP values to rank important attributes.
- Supports Optuna tuning, evaluation on test set, saving model & feature metadata.
"""

import os
import joblib
import json
import shap
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

# -----------------------------
# Paths
# -----------------------------
DATA_DIR = "data"
MODEL_DIR = "models"
OUT_DIR  = "outputs_xgb"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "train_df.parquet")
TEST_PATH  = os.path.join(DATA_DIR, "test_df.parquet")

MODEL_PATH       = os.path.join(MODEL_DIR, "xgb_model.pkl")
EXPLAINER_PATH   = os.path.join(MODEL_DIR, "shap_explainer.pkl")
FEATURES_PATH    = os.path.join(MODEL_DIR, "features.pkl")
TOP_ATTR_PATH    = os.path.join(MODEL_DIR, "top_attr_features.pkl")

# -----------------------------
# Load data
# -----------------------------
train_df = pd.read_parquet(TRAIN_PATH).copy()
test_df  = pd.read_parquet(TEST_PATH).copy()

# -----------------------------
# Feature engineering helpers
# -----------------------------
def detect_attribute_columns(df: pd.DataFrame):
    return [col for col in df.columns if col.startswith("additionalInfo/")]

def convert_object_columns_to_float(df: pd.DataFrame, columns):
    for col in columns:
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def prepare_features_targets(df: pd.DataFrame):
    coords = [c for c in ['location/lat','location/lng'] if c in df.columns]
    attr_cols = detect_attribute_columns(df)
    features = attr_cols + coords
    target = 'log_reviewsCount'
    return features, target

# -----------------------------
# Training
# -----------------------------
def fit_xgb_version_safe(model, X_tr, y_tr, X_va, y_va, early_rounds=80):
    """Trains XGB model with fallbacks for various versions."""
    try:
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                  verbose=False, early_stopping_rounds=early_rounds)
        return model
    except TypeError:
        pass

    try:
        from xgboost.callback import EarlyStopping
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                  verbose=False, callbacks=[EarlyStopping(rounds=early_rounds, save_best=True)])
        return model
    except Exception:
        pass

    try:
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return model
    except TypeError:
        pass

    model.fit(X_tr, y_tr)
    return model

def tune_xgb_hyperparams(X_tr, X_va, y_tr, y_va, n_trials: int = 40):
    """Runs Optuna hyperparameter search for XGBRegressor."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 2.0),
            "objective": "reg:squarederror",
            "random_state": 42,
            "tree_method": "gpu_hist",
            "predictor": "gpu_predictor",
        }
        model = xgb.XGBRegressor(**params)
        model = fit_xgb_version_safe(model, X_tr, y_tr, X_va, y_va)
        pred = model.predict(X_va)
        rmse = np.sqrt(mean_squared_error(y_va, pred))
        return rmse

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study.best_params

def train_xgb_model(train_df, n_trials: int = 40):
    """Train XGBoost model with Optuna hyperparameter tuning."""
    features = [c for c in train_df.columns if c.startswith("additionalInfo/")] + [
        "location/lat", "location/lng"
    ]
    target = "log_reviewsCount"

    X = train_df[features].copy()
    y = train_df[target]

    # Split into train/val
    from sklearn.model_selection import train_test_split
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)

    # Run Optuna tuning
    best_params = tune_xgb_hyperparams(X_tr, X_va, y_tr, y_va, n_trials=n_trials)

    # Train final model
    import xgboost as xgb
    model = xgb.XGBRegressor(**best_params)
    model.fit(X, y)

    # Build SHAP explainer
    import shap
    explainer = shap.Explainer(model, X)

    X_all = X.copy()
    # Compute top attributes
    sv = explainer(X_all)
    imp = np.abs(sv.values).mean(axis=0)
    imp_series = pd.Series(imp, index=X_all.columns).sort_values(ascending=False)
    top_attr_features = [f for f in imp_series.index if f.startswith("additionalInfo/")][:20]

    # Save artifacts
    save_xgb_model(model, features, explainer, MODEL_PATH)
    joblib.dump(top_attr_features, TOP_ATTR_PATH)

    print(f"[Model saved] {MODEL_PATH}")
    print(f"[Top attributes saved] {TOP_ATTR_PATH}")

    # Plot SHAP summary
    plt.figure(figsize=(18, 10))
    shap.summary_plot(sv.values, X_all, feature_names=X_all.columns, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # return model, explainer, features, top_attr_features
    return model, features, explainer

# -----------------------------
# Evaluation
# -----------------------------
def evaluate_xgb_model(model, features, test_df):
    model, features, _ = load_xgb_model(MODEL_PATH)

    X_test = test_df[features].copy()
    y_test = test_df["log_reviewsCount"]

    object_cols = X_test.select_dtypes(include="object").columns.tolist()
    X_test = convert_object_columns_to_float(X_test, object_cols)

    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))
    print(f"[TEST] RMSE: {rmse:.4f}  |  R²: {r2:.4f}")
    return rmse, r2

# -----------------------------
# Recommendation
# -----------------------------
def build_business_row(category, title, lat, lng, known_attributes=None, top_attr_features=None):
    row = {
        "categoryName": category,
        "title": title,
        "location/lat": lat,
        "location/lng": lng,
    }
    known_attributes = known_attributes or []
    top_attr_features = top_attr_features or joblib.load(TOP_ATTR_PATH)
    for attr in top_attr_features:
        row[attr] = 1.0 if attr in known_attributes else 0.0
    return pd.Series(row)

def recommend_for_business_shap(row: pd.Series, features=None, top_attr_features=None, explainer=None):
    if features is None:
        features = joblib.load(FEATURES_PATH)
    if top_attr_features is None:
        top_attr_features = joblib.load(TOP_ATTR_PATH)
    if explainer is None:
        explainer = joblib.load(EXPLAINER_PATH)

    df_row = pd.DataFrame([row])
    for col in features:
        if col not in df_row.columns:
            df_row[col] = 0.0
    df_row = df_row[features]

    object_cols = df_row.select_dtypes(include="object").columns.tolist()
    df_row = convert_object_columns_to_float(df_row, object_cols)

    sv_row = explainer(df_row)
    recs = [attr for attr in top_attr_features if row.get(attr, 0) < 0.5]
    return recs, sv_row
# -----------------------------
# Save/Load model

def save_xgb_model(model, features, explainer, path):
    joblib.dump(
        {"model": model, "features": features, "explainer": explainer},
        path
    )
    print(f"[Model saved] {path}")


def load_xgb_model(path):
    data = joblib.load(path)
    if not isinstance(data, dict) or "model" not in data:
        raise ValueError(f"[XGB] Invalid model file format at {path}")
    return data["model"], data["features"], data["explainer"]


# -----------------------------
# # CLI example
# # -----------------------------
# if __name__ == "__main__":
#     print("Training XGBoost+SHAP recommender...")
#     train_xgb_model(n_trials=40)
#     print("Evaluating model...")
#     evaluate_xgb_model()

#     test_row = build_business_row(
#         category="restaurant",
#         title="Restaurant-Bar La Villa Du Bifteck Enr",
#         lat=45.8847,
#         lng=-75.05669,
#         known_attributes=[]
#     )
#     recs, _ = recommend_for_business_shap(test_row)
#     print("Recommended attributes:", recs)
