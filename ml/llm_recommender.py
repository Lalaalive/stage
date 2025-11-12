# ml/llm_recommender.py
import os
os.environ['HF_HOME'] = './cache/huggingface'  # Use local cache instead of default
os.environ['TRANSFORMERS_CACHE'] = './cache/transformers'
os.environ['TORCH_HOME'] = './cache/torch'

import os
import torch
import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics import precision_score, recall_score, f1_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# 1. Model loading & attribute embeddings
# ===============================

def load_embedder(model_name="intfloat/multilingual-e5-base"):
    """Load multilingual sentence embedding model."""
    return SentenceTransformer(model_name, device=DEVICE)

def precompute_attribute_embeddings(embedder, attributes):
    """Encode attribute names into embeddings for fast similarity search."""
    return embedder.encode(attributes, convert_to_tensor=True, normalize_embeddings=True)

# ===============================
# 2. Recommenders
# ===============================

def recommend_from_text(description, embedder, attr_embeddings, all_attributes, known_attrs=None, top_k=10):
    """
    Recommend attributes from business description using cosine similarity on embeddings.
    """
    if not description or not description.strip():
        return []

    desc_emb = embedder.encode(description, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(desc_emb, attr_embeddings)[0]
    top_idx = torch.topk(sims, k=min(top_k, len(all_attributes)))[1].cpu().tolist()

    known_attrs = set(known_attrs or [])
    recs = [all_attributes[i] for i in top_idx if all_attributes[i] not in known_attrs]
    return recs[:top_k]

def recommend_for_business_hybrid(
    biz_title,
    biz_cat,
    biz_lat,
    biz_lng,
    description,
    known_attrs,
    shap_sim_recommender,
    embedder,
    attr_embeddings,
    all_attributes,
    allowed_attributes=None,
    K=10,
    alpha=0.4,
    beta=0.3
):
    """
    Blend SHAP+similarity with text-based recommendations.
    alpha = weight SHAP vs Similarity (inside shap_sim_recommender)
    beta  = weight Text vs (SHAP+Similarity)
    """
    known_attrs = known_attrs or []

    # 1) SHAP + Similarity side
    shap_sim_recs = shap_sim_recommender(
        biz_title, biz_cat, biz_lat, biz_lng, known_attrs, K, alpha
    )

    # 2) Text-based side
    candidate_attrs = allowed_attributes if allowed_attributes is not None else all_attributes
    text_recs = recommend_from_text(
        description, embedder, attr_embeddings, candidate_attrs, known_attrs, top_k=K
    )

    # 3) Blend
    n_text = int(beta * K)
    final = []
    seen = set()
    merged = text_recs[:n_text] + shap_sim_recs
    # Optional safety gate if allowed list provided
    if allowed_attributes is not None:
        allowed_set = set(allowed_attributes)
        merged = [a for a in merged if a in allowed_set]
    for r in merged:
        if r not in seen:
            final.append(r)
            seen.add(r)
        if len(final) >= K:
            break
    return final

# ===============================
# 3. Evaluation
# ===============================

def evaluate_text_and_hybrid(test_df, bin_cols, embedder, attr_embeddings, all_attributes,
                             shap_sim_recommender, K=10, alpha=0.4, beta=0.3, n_samples=200):
    """
    Compare text-only vs hybrid recommender on a subset of test_df.
    """
    results = {"text": [], "hybrid": []}
    sample_df = test_df.dropna(subset=["description"]).sample(
        n=min(n_samples, len(test_df)), random_state=42
    )

    for _, row in sample_df.iterrows():
        true_attrs = [c for c in bin_cols if row.get(c, 0) >= 0.5]
        if not true_attrs:
            continue

        # TEXT ONLY
        rec_text = recommend_from_text(row["description"], embedder, attr_embeddings, all_attributes, known_attrs=true_attrs, top_k=K)

        # HYBRID
        rec_hybrid = recommend_for_business_hybrid(
            row.get("title", ""),
            row.get("categoryName", ""),
            row.get("location/lat", np.nan),
            row.get("location/lng", np.nan),
            row.get("description", ""),
            true_attrs,
            shap_sim_recommender,
            embedder,
            attr_embeddings,
            all_attributes,
            K=K,
            alpha=alpha,
            beta=beta
        )

        y_true = np.array([1 if a in true_attrs else 0 for a in bin_cols])
        y_text = np.array([1 if a in rec_text else 0 for a in bin_cols])
        y_hybrid = np.array([1 if a in rec_hybrid else 0 for a in bin_cols])

        for name, y_pred in [("text", y_text), ("hybrid", y_hybrid)]:
            if y_pred.sum() == 0:
                continue
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            results[name].append((prec, rec, f1))

    # Aggregate
    summary = {}
    for k in results:
        if results[k]:
            arr = np.array(results[k])
            summary[k] = {
                "precision": float(arr[:, 0].mean()),
                "recall": float(arr[:, 1].mean()),
                "f1": float(arr[:, 2].mean()),
            }
    print("Evaluation Summary:", summary)
    return summary


import pandas as pd

def make_fake_test_df():
    data = [{
        "title": "Café du Centre",
        "categoryName": "cafe",
        "location/lat": 45.5017,
        "location/lng": -73.5673,
        "description": "Un lieu chaleureux qui propose du café artisanal et des pâtisseries.",
        "additionalInfo/Wi-Fi": 1,
        "additionalInfo/Terrasse": 0,
        "additionalInfo/Accès fauteuil roulant": 1,
    }]
    return pd.DataFrame(data)

def dummy_shap_sim_recommender(title, cat, lat, lng, known_attrs, K, alpha):
    return ["additionalInfo/Terrasse", "additionalInfo/Wi-Fi"]


if __name__ == "__main__":
    import pandas as pd

    # 1) Fake dataset
    test_df = make_fake_test_df()
    bin_cols = [c for c in test_df.columns if c.startswith("additionalInfo/")]

    # 2) Load model & embeddings
    embedder = load_embedder()
    attr_embeddings = precompute_attribute_embeddings(embedder, bin_cols)

    # 3) Pick a description to test
    desc = test_df.loc[0, "description"]
    print("\n--- Text-only Recommendation ---")
    print(recommend_from_text(desc, embedder, attr_embeddings, bin_cols, top_k=5))

    # 4) Hybrid recommendation
    recs = recommend_for_business_hybrid(
        biz_title="Café du Centre",
        biz_cat="cafe",
        biz_lat=45.5017,
        biz_lng=-73.5673,
        description=desc,
        known_attrs=[],
        shap_sim_recommender=dummy_shap_sim_recommender,
        embedder=embedder,
        attr_embeddings=attr_embeddings,
        all_attributes=bin_cols,
        K=5,
        alpha=0.4,
        beta=0.5
    )
    print("\n--- Hybrid Recommendation ---")
    print(recs)

    # 5) Evaluate on fake dataset
    print("\n--- Evaluation ---")
    metrics = evaluate_text_and_hybrid(
        test_df,
        bin_cols,
        embedder,
        attr_embeddings,
        bin_cols,
        dummy_shap_sim_recommender,
        K=5
    )
    print(metrics)
