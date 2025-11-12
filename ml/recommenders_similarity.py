# ml/recommenders_similarity.py
"""
Similarity + Popularity blended recommender for GMB attribute suggestions.
- Uses proximity (Haversine) and category similarity.
- Supports Optuna tuning with joint Recall+Coverage objective.
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from dataclasses import dataclass
from sklearn.model_selection import StratifiedKFold
import optuna
import datetime, logging
from ml.category_dict import build_category_attribute_dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


# -----------------------------
# Paths
# -----------------------------
DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
TRAIN_PATH = os.path.join(DATA_DIR, "train_df.parquet")
TEST_PATH  = os.path.join(DATA_DIR, "test_df.parquet")
PARAMS_PATH = os.path.join(MODEL_DIR, "sim_params.json")
OUT_DIR    = "outputs_similarity"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
train_df = pd.read_parquet(TRAIN_PATH).copy()
test_df  = pd.read_parquet(TEST_PATH).copy()

# -----------------------------
# Category key helper
# -----------------------------
def build_category_key(row):
    if not pd.isna(row.get("parent_id", np.nan)):
        return f"parent_{int(row['parent_id'])}"
    return str(row["categoryName"]).strip().lower()

train_df["categoryKey"] = train_df.apply(build_category_key, axis=1)
test_df["categoryKey"]  = test_df.apply(build_category_key, axis=1)

# Ensure all keys are plain strings (avoid lists or other types)
train_df["categoryKey"] = train_df["categoryKey"].apply(
    lambda x: ", ".join(x) if isinstance(x, list) else str(x).strip().lower()
)
test_df["categoryKey"] = test_df["categoryKey"].apply(
    lambda x: ", ".join(x) if isinstance(x, list) else str(x).strip().lower()
)

print("[DEBUG unique cat types]", train_df["categoryKey"].map(type).value_counts().head())

# -----------------------------
# Binary attribute columns
# -----------------------------
binary_prefixes = [
    "additionalInfo/AccessibilitÃ©/",
    "additionalInfo/Amenities/",
    "additionalInfo/Animaux de compagnie/",
    "additionalInfo/ClientÃ¨le/",
    "additionalInfo/Enfants/",
    "additionalInfo/Fournis par l'Ã©tablissement/",
    "additionalInfo/Offre/",
    "additionalInfo/Paiements/",
    "additionalInfo/Parking/",
    "additionalInfo/Planning/",
    "additionalInfo/Points forts/",
    "additionalInfo/Recyclage/",
    "additionalInfo/Services/",
    "additionalInfo/Services de restauration/",
    "additionalInfo/Services disponibles/",
]
bin_cols = [c for c in train_df.columns if any(c.startswith(p) for p in binary_prefixes)]

for d in (train_df, test_df):
    d[bin_cols] = d[bin_cols].fillna(0.0)

# -----------------------------
# Precompute structures
# -----------------------------
lat_tr = train_df.get("location/lat", pd.Series([np.nan]*len(train_df))).to_numpy(dtype=float)
lng_tr = train_df.get("location/lng", pd.Series([np.nan]*len(train_df))).to_numpy(dtype=float)
cat_tr = train_df["categoryKey"].astype(str).to_numpy()
B_tr   = train_df[bin_cols].to_numpy(dtype=float)

eps = 1e-6
global_prev = (B_tr.mean(axis=0) + eps).astype(np.float32)

# per-category prevalence
cat_prev_map = {}
for cat_name, g in train_df.groupby("categoryKey"):
    if len(g) > 0:
        prev = (g[bin_cols].to_numpy(dtype=float).mean(axis=0) + eps).astype(np.float32)
        cat_prev_map[cat_name] = prev

# allowed attributes per categoryKey, sourced from authoritative CSV when available
# Step 1: allowed by raw categoryName
allowed_by_catname, _bin_cols_src = build_category_attribute_dict(TRAIN_PATH)

# Step 2: map to categoryKey by union of member categories
def _norm(s):
    return str(s).strip().lower()

category_allowed_attrs = {}
for key, g in train_df.groupby("categoryKey"):
    child_cats = set(g["categoryName"].astype(str).map(_norm).unique())
    allowed_union = set()
    for c in child_cats:
        allowed_union.update(allowed_by_catname.get(c, []))
    # keep only attributes present in current bin_cols
    category_allowed_attrs[_norm(key)] = [c for c in allowed_union if c in bin_cols]

col2idx = {c: i for i, c in enumerate(bin_cols)}
cat_allowed_mask = {}
for cat_name, allowed_cols in category_allowed_attrs.items():
    key = _norm(cat_name)
    m = np.zeros(len(bin_cols), dtype=bool)
    for c in allowed_cols:
        if c in col2idx:
            m[col2idx[c]] = True
    cat_allowed_mask[key] = m

all_true_mask = np.ones(len(bin_cols), dtype=bool)

def get_cat_mask_and_prev(cat_name: str):
    if isinstance(cat_name, list):
        cat_name = ", ".join(map(str, cat_name))

    key = str(cat_name).strip().lower()
    mask = cat_allowed_mask.get(key, all_true_mask)
    prev = cat_prev_map.get(key, global_prev)
    return mask, prev

# popularity baseline
M_POP = 10
cat_pop_baseline = {}
for cat_name, g in train_df.groupby("categoryKey"):
    if len(g) == 0:
        continue
    preval = g[bin_cols].mean().sort_values(ascending=False)
    cat_pop_baseline[cat_name] = preval.head(M_POP).index.tolist()

# -----------------------------
# Haversine helper
# -----------------------------
def haversine_km(lat1, lon1, lat2_vec, lon2_vec):
    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2_vec), np.radians(lon2_vec)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(a))

# -----------------------------
# Recommender
# -----------------------------
def recommend_for_business_similarity(row: pd.Series, params: dict, K: int = 10):
    import numpy as np
    import logging
    logger = logging.getLogger(__name__)

    def _norm_cat(x):
        if isinstance(x, (list, tuple, set)):
            x = next(iter(x), "")
        if isinstance(x, np.ndarray):
            x = x.item() if x.size else ""
        return str(x).strip().lower()

    try:
        cat0 = _norm_cat(row.get("categoryKey", ""))
        lat0 = float(row.get("location/lat", np.nan))
        lng0 = float(row.get("location/lng", np.nan))
    except Exception as e:
        logger.warning(f"[!!!] Normalization error in category/coords: {e}")
        cat0, lat0, lng0 = "", np.nan, np.nan

    # Defensive conversion
    for col in bin_cols:
        val = row.get(col, 0)
        if isinstance(val, list):
            row[col] = float(val[0]) if val else 0.0
        elif pd.isna(val):
            row[col] = 0.0

    row_attrs = np.array([row.get(c, 0.0) for c in bin_cols], dtype=float)

    # --- Extra Debug ---
    for c in bin_cols:
        val = row.get(c, None)
        if isinstance(val, list):
            print(f"[DEBUG] Found list in column {c}: {val}")

    same_cat_idx = np.where(cat_tr == cat0)[0]
    if same_cat_idx.size == 0:
        return cat_pop_baseline.get(cat0, [])[:K]

    if np.isfinite(lat0) and np.isfinite(lng0):
        d = haversine_km(lat0, lng0, lat_tr[same_cat_idx], lng_tr[same_cat_idx])
        order = np.argsort(d)
        nbrs = same_cat_idx[order[:params["topn_neighbors"]]]
    else:
        nbrs = same_cat_idx[:params["topn_neighbors"]]

    if nbrs.size == 0:
        return cat_pop_baseline.get(cat0, [])[:K]

    w = np.ones(nbrs.size) / nbrs.size
    local_wfreq = (w @ B_tr[nbrs])

    cat_mask, cat_prev = get_cat_mask_and_prev(cat0)
    lift_cat = local_wfreq / cat_prev

    s = max(1e-9, params["w_freq"] + params["w_lift"])
    w_freq, w_lift = params["w_freq"]/s, params["w_lift"]/s
    score = w_freq * local_wfreq + w_lift * lift_cat

    score[row_attrs >= 0.5] = 0.0
    # enforce that only allowed attributes for that category can be recommended
    if cat_mask is not None:
        score[~cat_mask] = 0.0


    keep = np.argsort(-score)[:K]
    sim_recs = [bin_cols[j] for j in keep if score[j] > 0]

    base_recs = cat_pop_baseline.get(cat0, [])
    blended = sim_recs + base_recs
    seen, final = set(), []
    for a in blended:
        if a not in seen:
            final.append(a)
            seen.add(a)
        if len(final) >= K:
            break
    # Ensure only category-allowed attributes are kept
    final = [a for a in final if cat_mask[col2idx[a]]]

    return final

# -----------------------------
# Coverage reference set (SHAP or fallback)
# -----------------------------
TOP_M_REF = 20
def load_shap_ref_or_fallback():
    candidates = [
        "outputs_xgb/top_features_new_ranges.csv",
        "outputs_final_coord_new/top_features_new_ranges.csv",
    ]
    ref_list = None
    for p in candidates:
        if os.path.exists(p):
            try:
                df_ref = pd.read_csv(p)
                if df_ref.shape[1] == 1:
                    ref_list = df_ref.iloc[:,0].dropna().astype(str).tolist()
                else:
                    for col in df_ref.columns:
                        if "feature" in col.lower() or "name" in col.lower():
                            ref_list = df_ref[col].dropna().astype(str).tolist()
                            break
                if ref_list: break
            except Exception: pass
    if not ref_list:
        gp = pd.Series(B_tr.mean(axis=0), index=bin_cols).sort_values(ascending=False)
        ref_list = gp.head(TOP_M_REF).index.tolist()
    return set(ref_list)

# -----------------------------
# Optuna tuning (joint objective)
# -----------------------------
@dataclass
class EvalConfig:
    K: int = 10
    n_trials: int = 40
    seed: int = 42
    max_eval_rows: int = 2000
    beta: float = 0.3   # weight for coverage

def make_joint_objective(cfg: EvalConfig, train_idx, val_idx, shap_ref_set):
    rng = np.random.RandomState(cfg.seed)
    masked_truth = {}
    for i in val_idx:
        pos = np.where(B_tr[i] >= 0.5)[0]
        if pos.size == 0: continue
        masked_truth[i] = set(rng.choice(pos, size=1, replace=False).tolist())

    eval_rows = np.array(val_idx)
    if eval_rows.size > cfg.max_eval_rows:
        eval_rows = rng.choice(eval_rows, size=cfg.max_eval_rows, replace=False)

    def objective(trial):
        params = {
            "radius_km": trial.suggest_float("radius_km", 0.5, 15.0),
            "topn_neighbors": trial.suggest_int("topn_neighbors", 10, 80, step=10),
            "w_freq": trial.suggest_float("w_freq", 0.2, 1.2),
            "w_lift": trial.suggest_float("w_lift", 0.0, 1.0),
            "alpha_baseline": trial.suggest_float("alpha_baseline", 0.2, 0.8)
        }

        hits, total, cov_ratios = 0, 0, []
        for i in eval_rows:
            gt = masked_truth.get(i, set())
            if not gt: continue
            row = train_df.iloc[i]
            recs = recommend_for_business_similarity(row, params, K=cfg.K)
            hits += len(set(recs) & {bin_cols[g] for g in gt})
            total += len(gt)
            if recs:
                overlap = sum(1 for a in recs if a in shap_ref_set)
                cov_ratios.append(overlap / len(recs))

        recall = hits / max(1, total)
        coverage = float(np.mean(cov_ratios)) if cov_ratios else 0.0
        return (1 - cfg.beta) * recall + cfg.beta * coverage
    return objective

def tune_similarity_params(cfg: EvalConfig = EvalConfig()):
    shap_ref_set = load_shap_ref_or_fallback()
    idx_all = np.arange(train_df.shape[0])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    for tr_idx, va_idx in skf.split(idx_all, cat_tr): break

    study = optuna.create_study(direction="maximize")
    study.optimize(make_joint_objective(cfg, tr_idx, va_idx, shap_ref_set),
                   n_trials=cfg.n_trials, show_progress_bar=True)

    best_params = study.best_params
    with open(PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    print(f"[Tuning completed] Best joint score = {study.best_value:.4f}")
    print(f"Best params saved to {PARAMS_PATH}")
    
    logger = logging.getLogger(__name__)

    version_tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    logger.info("=" * 60)
    logger.info(f"[Similarity Tuning Summary] â€” Run ID: {version_tag}")
    logger.info(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Best joint score: {study.best_value:.4f}")
    for k, v in best_params.items():
        logger.info(f"   - {k}: {v}")
    logger.info(f"Saved to: {PARAMS_PATH}")
    logger.info("=" * 60)
    return best_params


def load_best_similarity_params():
    if not os.path.exists(PARAMS_PATH):
        raise FileNotFoundError(f"No saved similarity params found at {PARAMS_PATH}")
    with open(PARAMS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# Similarity Index Build / Load (Stub)
# -----------------------------

def build_similarity_index(train_df: pd.DataFrame, save_path: str = os.path.join(MODEL_DIR, "similarity_index.faiss")):
    """
    In this project, we don't use FAISS but we keep this stub to align with the main.py pipeline.
    It simply runs Optuna tuning and saves the best parameters as a 'similarity index'.
    """
    print("[Similarity] Building similarity index (actually tuning params)...")
    best_params = tune_similarity_params()
    with open(save_path.replace(".faiss", "_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    print(f"[Similarity] Params saved to {save_path.replace('.faiss', '_params.json')}")
    return best_params


def load_similarity_index(save_path: str = os.path.join(MODEL_DIR, "similarity_index.faiss")):
    """
    Load the 'similarity index' (really just the tuned parameters) from disk.
    """
    params_path = save_path.replace(".faiss", "_params.json")
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"[Similarity] No saved index params found at {params_path}")
    with open(params_path, "r", encoding="utf-8") as f:
        params = json.load(f)
    print(f"[Similarity] Loaded similarity params from {params_path}")
    return params


# -----------------------------
# CLI example
# -----------------------------
if __name__ == "__main__":
    print("Running Optuna tuning for similarity recommender...")
    tune_similarity_params()

