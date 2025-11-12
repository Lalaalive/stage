# ml/evaluation.py

import numpy as np
import pandas as pd
from typing import Callable, Dict, List
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm
import matplotlib.pyplot as plt

# =========================================================
# 1. Ranking Metrics
# =========================================================

def ndcg_at_k(y_true: np.ndarray, y_pred_scores: np.ndarray, k: int) -> float:
    """Compute NDCG@k (Normalized Discounted Cumulative Gain)."""
    order = np.argsort(-y_pred_scores)[:k]
    gains = y_true[order]
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = np.sum(gains * discounts)

    ideal_order = np.argsort(-y_true)[:k]
    ideal_gains = y_true[ideal_order]
    ideal_dcg = np.sum(ideal_gains * discounts)

    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


# =========================================================
# 2. Core Evaluation Function
# =========================================================

def evaluate_recommender(
    df: pd.DataFrame,
    bin_cols: List[str],
    recommender_fn: Callable,
    k: int = 10,
    n_samples: int = 1000,
    score_fn: Callable = None,
    verbose: bool = True
) -> Dict[str, float]:
    """Evaluate one recommender on precision, recall, F1, NDCG@k."""
    metrics = {"precision": [], "recall": [], "f1": [], "ndcg": []}

    df_sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    iterator = tqdm(df_sample.iterrows(), total=len(df_sample), desc="Evaluating") if verbose else df_sample.iterrows()

    for _, row in iterator:
        true_attrs = [c for c in bin_cols if row.get(c, 0) >= 0.5]
        if not true_attrs:
            continue

        recs = recommender_fn(row, k)
        if not recs:
            continue

        # Handle two formats: [(attr, score)] or [attr]
        if isinstance(recs[0], tuple):
            rec_attrs, rec_scores = zip(*recs)
        else:
            rec_attrs = recs
            rec_scores = [score_fn(a) if score_fn else 1.0 for a in rec_attrs]

        y_true = np.array([1 if c in true_attrs else 0 for c in bin_cols])
        y_pred = np.array([1 if c in rec_attrs else 0 for c in bin_cols])
        y_scores = np.array([rec_scores[rec_attrs.index(c)] if c in rec_attrs else 0 for c in bin_cols])

        if y_pred.sum() == 0:
            continue

        metrics["precision"].append(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"].append(recall_score(y_true, y_pred, zero_division=0))
        metrics["f1"].append(f1_score(y_true, y_pred, zero_division=0))
        metrics["ndcg"].append(ndcg_at_k(y_true, y_scores, k))

    return {m: float(np.mean(vals)) if vals else 0.0 for m, vals in metrics.items()}


# =========================================================
# 3. Comparison Across Recommenders
# =========================================================

def compare_recommenders(
    df: pd.DataFrame,
    bin_cols: List[str],
    recommenders: Dict[str, Callable],
    k: int = 10,
    n_samples: int = 1000,
    verbose: bool = True
) -> pd.DataFrame:
    """Evaluate and compare multiple recommenders on all metrics."""
    results = []
    for name, fn in recommenders.items():
        if verbose:
            print(f"\n--- Evaluating {name} ---")
        res = evaluate_recommender(df, bin_cols, fn, k=k, n_samples=n_samples, verbose=verbose)
        res["model"] = name
        results.append(res)
    return pd.DataFrame(results).set_index("model")


# =========================================================
# 4. Coverage Evaluation
# =========================================================

def evaluate_coverage(
    df: pd.DataFrame,
    bin_cols: List[str],
    recommender_fn: Callable,
    reference_set: set,
    k: int = 10,
    n_samples: int = 1000
) -> float:
    """Compute average coverage ratio with a reference set (e.g. SHAP top attributes)."""
    ratios = []
    df_sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    for _, row in df_sample.iterrows():
        recs = recommender_fn(row, k)
        if not recs:
            continue
        rec_attrs = [a if not isinstance(a, tuple) else a[0] for a in recs]
        overlap = sum(1 for a in rec_attrs if a in reference_set)
        ratios.append(overlap / len(rec_attrs))
    return float(np.mean(ratios)) if ratios else 0.0


# =========================================================
# 5. Recall@k per Category
# =========================================================

def recall_per_category(
    df: pd.DataFrame,
    bin_cols: List[str],
    recommender_fn: Callable,
    category_col: str = "categoryKey",
    k: int = 10,
    n_samples: int = 1000
) -> pd.DataFrame:
    """Compute Recall@k averaged per category."""
    cat_recalls = {}

    df_sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    for _, row in df_sample.iterrows():
        category = row.get(category_col, "unknown")
        true_attrs = [c for c in bin_cols if row.get(c, 0) >= 0.5]
        if not true_attrs:
            continue

        recs = recommender_fn(row, k)
        if not recs:
            continue

        rec_attrs = [a if not isinstance(a, tuple) else a[0] for a in recs]
        recall_val = len(set(true_attrs) & set(rec_attrs)) / len(true_attrs)

        if category not in cat_recalls:
            cat_recalls[category] = []
        cat_recalls[category].append(recall_val)

    summary = [
        {"category": cat, "recall@k": float(np.mean(vals))}
        for cat, vals in cat_recalls.items()
    ]
    return pd.DataFrame(summary).sort_values("recall@k", ascending=False)


# =========================================================
# 6. Plotting Helpers
# =========================================================

def plot_metrics_comparison(results_df: pd.DataFrame, save_path: str = None):
    """Bar plot comparing precision, recall, f1, ndcg across models."""
    ax = results_df.plot(kind="bar", figsize=(10, 6))
    plt.title("Model Comparison on Recommendation Metrics")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_recall_per_category(recall_df: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """Horizontal bar plot for Recall@k per category."""
    top_df = recall_df.head(top_n)
    plt.figure(figsize=(10, 7))
    plt.barh(top_df["category"], top_df["recall@k"], color="steelblue")
    plt.xlabel("Recall@k")
    plt.title(f"Top {top_n} Categories by Recall@k")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


# =========================================================
# 7. CLI Test
# =========================================================

if __name__ == "__main__":
    print("[Evaluation] Demo with dummy data + plotting")

    dummy_bin_cols = ["a1", "a2", "a3", "a4"]
    df = pd.DataFrame([
        {"categoryKey": "restaurant", "a1": 1, "a3": 1},
        {"categoryKey": "museum", "a2": 1, "a4": 1},
        {"categoryKey": "café", "a1": 1, "a4": 1},
    ])

    def recommender_dummy(row, k):
        return ["a1", "a3"]

    results = compare_recommenders(df, dummy_bin_cols, {"dummy": recommender_dummy}, k=2)
    print(results)
    plot_metrics_comparison(results)

    recall_df = recall_per_category(df, dummy_bin_cols, recommender_dummy, k=2)
    print(recall_df)
    plot_recall_per_category(recall_df)
