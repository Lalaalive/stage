# ml/predictor.py
import os
import logging
import torch
import numpy as np
import pandas as pd
import shap

from ml.utils import load_dataframe, print_section
from ml.recommenders_xgb import load_xgb_model
from ml.llm_recommender import load_embedder, precompute_attribute_embeddings
from ml.llm_category_scenarios import load_llm
from ml.recommenders_similarity import (
    build_similarity_index,
    load_similarity_index,
    recommend_for_business_similarity,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# 1. Model Loading
def load_all_models(models_dir: str = "./models", *, load_llm_flag: bool = True, precompute_attr_embeddings_flag: bool = True, load_similarity_flag: bool = True):
    print_section("Initialisation des modÃ¨les")
    torch.cuda.empty_cache()

    from ml.category_dict import build_category_attribute_dict
    from ml.utils import load_dataframe

    # ===  Load SentenceTransformer first ===
    embedder = load_embedder()
    try:
        embedder._target_device = torch.device("cpu")
    except Exception:
        pass

    logger.info("[-] SentenceTransformer chargÃ©")

    # === 2 Load category â†’ allowed attributes ===
    category_allowed_attrs, bin_cols = build_category_attribute_dict("./data/train_df.parquet")
    logger.info(f"[-] Dictionnaire des attributs par catÃ©gorie chargÃ© ({len(category_allowed_attrs)} catÃ©gories)")

    # === 3ï¸ Compute embeddings for all binary attributes ===
    attr_embeddings = precompute_attribute_embeddings(embedder, bin_cols)
    logger.info(f"[-] {len(bin_cols)} attributs binaires encodÃ©s")

    # === 4ï¸ Load XGBoost model ===
    xgb_model_path = os.path.join(models_dir, "xgb_model.pkl")
    if not os.path.exists(xgb_model_path):
        raise FileNotFoundError(f" Fichier XGBoost non trouvÃ© : {xgb_model_path}")
    xgb_model, features, shap_explainer = load_xgb_model(xgb_model_path)
    logger.info(f"[-] XGBoost model chargÃ© ({len(features)} features)")

    # === 5ï¸ Load Similarity parameters ===
    params_path = os.path.join(models_dir, "similarity_index_params.json")

    if not os.path.exists(params_path):
        logger.warning("[!!!] Fichier Similarity non trouvÃ© â€” reconstruction en cours...")
        df_train = load_dataframe("./data/train_df.parquet")
        sim_index = build_similarity_index(df_train, save_path=params_path)
        logger.info("[-] ParamÃ¨tres de similaritÃ© reconstruits et sauvegardÃ©s")
    else:
        sim_index = load_similarity_index(params_path)
        logger.info("[-] ParamÃ¨tres de similaritÃ© chargÃ©s (sim_index)")

    # === 6ï¸ Load LLM (Zephyr-7B) ===
    llm_pipe = load_llm("HuggingFaceH4/zephyr-7b-alpha")
    logger.info("[-] LLM Zephyr chargÃ©")

    return {
    "xgb_model": xgb_model,
    "features": features,
    "shap_explainer": shap_explainer,
    "sim_index": sim_index, 
    "embedder": embedder,
    "attr_embeddings": attr_embeddings,
    "bin_cols": bin_cols,
    "llm_pipe": llm_pipe,
    "category_allowed_attrs": category_allowed_attrs,
}


# ------------------------------------------------------------
# 2. Recommender Wrappers
# ------------------------------------------------------------
def recommend_xgb_shap(row, k, model, features, shap_explainer, category_allowed_attrs=None):
    cat = str(row.get("categoryKey", "")).strip().lower()

    # Load precomputed SHAP category profiles
    import joblib, os
    profiles_path = "./models/category_shap_profiles.pkl"
    if os.path.exists(profiles_path):
        category_profiles = joblib.load(profiles_path)
        if cat in category_profiles:
            return category_profiles[cat][:k]

    # Fallback (if category missing)
    return [f for f in features if f.startswith("additionalInfo/")][:k]


def recommend_similarity(row, k, sim_index):
    """Recommend attributes based on the similarity index (Optuna params)."""
    try:
        # Flatten any list values inside sim_index
        if isinstance(sim_index, dict):
            params = {key: (val[0] if isinstance(val, (list, tuple)) else val)
                      for key, val in sim_index.items()}
        else:
            logger.warning("[!!!] sim_index is not a dict â€” using default params")
            params = {
                "radius_km": 5.0,
                "topn_neighbors": 30,
                "w_freq": 0.8,
                "w_lift": 0.5,
                "alpha_baseline": 0.4,
            }

        # Call the recommender
        return recommend_for_business_similarity(row, params, K=k)

    except Exception as e:
        logger.warning(f"[!!!] Erreur dans la similaritÃ© : {e}")
        return []


def recommend_text_llm(row, k, embedder, attr_embeddings, bin_cols, category_allowed_attrs=None):
    """Recommend attributes based on textual embedding similarity."""
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    text = str(row.get("description", "") or row.get("brief", ""))
    if not text.strip():
        return []

    # Encode on GPU but convert to CPU NumPy for sklearn
    q_emb = embedder.encode([text], convert_to_tensor=True, normalize_embeddings=True)

    # Ensure both embeddings are on CPU
    q_emb_np = q_emb.detach().cpu().numpy()
    attr_emb_np = (
        attr_embeddings.detach().cpu().numpy()
        if torch.is_tensor(attr_embeddings)
        else np.array(attr_embeddings)
    )

    sims = cosine_similarity(q_emb_np, attr_emb_np)[0]
    top_idx = np.argsort(-sims)[:k]

    raw_recs = [bin_cols[i] for i in top_idx]

    # Optional category-based filtering (try key, then plain category/name)
    if category_allowed_attrs:
        cat_key = str(row.get("categoryKey", "")).strip().lower()
        plain_cat = str(row.get("category", row.get("categoryName", ""))).strip().lower()
        allowed = None
        if cat_key in category_allowed_attrs:
            allowed = set(category_allowed_attrs[cat_key])
        elif plain_cat in category_allowed_attrs:
            allowed = set(category_allowed_attrs[plain_cat])
        if allowed is not None:
            raw_recs = [a for a in raw_recs if a in allowed]

    return raw_recs


    # return [bin_cols[i] for i in top_idx]


# ------------------------------------------------------------
# 3. Unified Recommender (used by Streamlit app)
# ------------------------------------------------------------

def recommend_all(
    name, category, latitude, longitude, description,
    xgb_model, features, shap_explainer, sim_params,
    embedder, attr_embeddings, bin_cols,
    category_allowed_attrs=None, top_k=5, exclude_attrs=None
):
    try:
        row = {
            "name": name,
            "categoryKey": category,
            "location/lat": latitude,
            "location/lng": longitude,
            "description": description,
            "brief": description,
        }

        # normalize category name
        if isinstance(category, list):
            category = ", ".join(map(str, category))
        category = str(category).strip().lower()
        row["categoryKey"] = category

        for f in features:
            if f not in row:
                row[f] = 0

        rec_xgb = recommend_xgb_shap(row, top_k, xgb_model, features, shap_explainer)
        rec_sim = recommend_similarity(row, top_k, sim_params)
        rec_text = recommend_text_llm(row, top_k, embedder, attr_embeddings, bin_cols, category_allowed_attrs)
        exclude_attrs = set(exclude_attrs or [])

        # --- normalize all names to their last token for comparison ---
        def normalize(a):
            """Extracts the readable attribute name (e.g., 'Wi-Fi' from 'additionalInfo/Amenities/0/Wi-Fi')."""
            if not isinstance(a, str):
                return ""
            parts = a.split("/")
            return parts[-1].strip().lower()

        exclude_norm = {normalize(a) for a in exclude_attrs}

        # Allowed attributes for this category
        allowed = set(category_allowed_attrs.get(category, [])) if category_allowed_attrs else set()

        allowed_norm = {normalize(a) for a in allowed}

        # --- Get raw recommendations (unfiltered) ---
        rec_xgb = recommend_xgb_shap(row, top_k * 5, xgb_model, features, shap_explainer)
        rec_sim = recommend_similarity(row, top_k * 5, sim_params)
        rec_text = recommend_text_llm(row, top_k * 5, embedder, attr_embeddings, bin_cols, category_allowed_attrs)

        def filter_and_refill(attrs):
            """Filter out excluded or disallowed attributes, and refill up to top_k."""
            filtered = []
            seen = set()

            # Normalize everything once to speed up checks
            attrs_norm = [(a, normalize(a)) for a in attrs]

            # First pass â€” add valid and unseen attributes
            for a, n in attrs_norm:
                if (a in allowed or n in allowed_norm) and n not in exclude_norm and n not in seen:
                    filtered.append(a)
                    seen.add(n)
                if len(filtered) >= top_k:
                    return filtered  # stop early if we already have enough

            # If not enough, try to refill with next-best valid ones
            if len(filtered) < top_k:
                for a, n in attrs_norm:
                    if n not in seen and n not in exclude_norm:  # allow less strict refill
                        filtered.append(a)
                        seen.add(n)
                    if len(filtered) >= top_k:
                        break

            return filtered[:top_k]


        rec_xgb = filter_and_refill(rec_xgb)
        rec_sim = filter_and_refill(rec_sim)
        rec_text = filter_and_refill(rec_text)

        return {"xgb": rec_xgb, "similarity": rec_sim, "text": rec_text}
        
    except Exception as e:
        import traceback
        print("[ERROR] recommend_all failed:", e)
        traceback.print_exc()
        return {"xgb": [], "similarity": [], "text": []}

# def recommend_all(
#     name, category, latitude, longitude, description,
#     xgb_model, features, shap_explainer, sim_params,
#     embedder, attr_embeddings, bin_cols,
#     category_allowed_attrs=None, top_k=5
# ):
#     # logger.info(f"[Debug] categoryKey={category}")
#     # Normalize category
#     def _scalar(x, default=""):
#         if isinstance(x, (list, tuple, set)):
#             return next(iter(x), default)
#         return x
#     category = str(_scalar(category, "")).strip().lower()
#     if category not in category_allowed_attrs and category.capitalize() in category_allowed_attrs:
#         category = category.capitalize()


#     # Normalize coordinates
#     def _float(x):
#         try:
#             return float(_scalar(x, np.nan))
#         except Exception:
#             return np.nan

#     latitude = _float(latitude)
#     longitude = _float(longitude)

#     # Build row
#     row = {
#         "name": str(name or "").strip(),
#         "categoryKey": category,
#         "location/lat": latitude,
#         "location/lng": longitude,
#         "description": str(description or ""),
#         "brief": str(description or ""),
#     }

#     # Ensure every binary column exists in row
#     for f in features:
#         if f not in row:
#             row[f] = 0.0

#     for c in bin_cols:
#         if c not in row:
#             row[c] = 0.0

#     logger.info(f"[Debug] categoryKey={category}, lat={latitude}, lng={longitude}")

#     rec_xgb = recommend_xgb_shap(row, top_k, xgb_model, features, shap_explainer, category_allowed_attrs)
#     rec_sim = recommend_similarity(row, top_k, sim_params)
#     rec_text = recommend_text_llm(row, top_k, embedder, attr_embeddings, bin_cols, category_allowed_attrs)

#     # Category filter
#     # # Apply category filtering for all recommenders
#     # if category_allowed_attrs and category in category_allowed_attrs:
#     #     allowed = set(category_allowed_attrs[category])
#     #     results_filtered = {}
#     #     for model_name, recs in {
#     #         "xgb": rec_xgb,
#     #         "similarity": rec_sim,
#     #         "text": rec_text
#     #     }.items():
#     #         results_filtered[model_name] = [a for a in recs if a in allowed]
#     # else:
#     #     results_filtered = {
#     #         "xgb": rec_xgb,
#     #         "similarity": rec_sim,
#     #         "text": rec_text
#     #     }

#     # return results_filtered

#     # Apply category filtering if available
#     if category_allowed_attrs:
#         cat_key = str(category).strip().lower()
#         if cat_key in category_allowed_attrs:
#             allowed = set(category_allowed_attrs[cat_key])
#         elif f"parent_{category}".lower() in category_allowed_attrs:
#             allowed = set(category_allowed_attrs[f"parent_{category}".lower()])
#         else:
#             allowed = set()
        
#         if allowed:
#             rec_xgb = [a for a in rec_xgb if a in allowed]
#             rec_sim = [a for a in rec_sim if a in allowed]
#             rec_text = [a for a in rec_text if a in allowed]



#     # return {"xgb": rec_xgb, "similarity": rec_sim, "text": rec_text}


def format_attributes(attr_list):
    """
    Clean attribute paths like 'additionalInfo/.../...'
    and return a formatted numbered list.
    """
    clean_list = []
    for attr in attr_list:
        if not isinstance(attr, str):
            continue
        # Remove prefixes like "additionalInfo/Services disponibles/"
        parts = attr.split("/")
        clean = parts[-1] if parts else attr
        clean_list.append(clean)

    # Number each attribute
    lines = [f"{i+1}. {a}" for i, a in enumerate(clean_list)]
    return "\n".join(lines)


