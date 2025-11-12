# ml/category_dict.py

import os
import pandas as pd
import pyarrow.parquet as pq
from collections import defaultdict
from ml.utils import load_dataframe
from typing import Tuple, List


def _norm(s: str) -> str:
    return str(s).strip().lower()


def _detect_bin_cols(df: pd.DataFrame):
    return [c for c in df.columns if str(c).startswith("additionalInfo/")]


def build_category_attribute_dict(
    train_path: str = "./data/train_df.parquet",
    catalog_csv: str = "./category_attributes_final.csv",
) -> Tuple[dict, List[str]]:
    """
    Build category-to-attributes mapping with optimized memory usage.

    Priority:
      - If catalog_csv exists (authoritative list), restrict to attributes present
        for each category in that CSV. Only attributes available in train_df are returned.
      - Otherwise, fallback to data‑driven allowance: any attribute with >=10% positives
        within the category in train_df.

    Returns: (dict category -> [bin_col,...], list bin_cols)
    Keys are normalized (lowercased, stripped) category names.
    """
    train_df = load_dataframe(train_path)
    train_df["categoryName"] = train_df["categoryName"].astype(str).map(_norm)

    bin_cols = _detect_bin_cols(train_df)

    # Map each binary column to a readable attribute label (last token)
    def pretty(col: str) -> str:
        return _norm(col.split("/")[-1])

    col_pretty = {c: pretty(c) for c in bin_cols}

    category_allowed_attrs: dict[str, list[str]] = {}

    # 1) Authoritative CSV path
    if os.path.exists(catalog_csv):
        cat_df = pd.read_csv(catalog_csv)
        # Normalize inputs
        cat_df["category_name"] = cat_df["category_name"].astype(str).map(_norm)
        cat_df["attribute_name"] = cat_df["attribute_name"].astype(str).map(_norm)

        allowed_by_cat = defaultdict(set)
        for cat, grp in cat_df.groupby("category_name"):
            allowed_pretty = set(grp["attribute_name"].dropna().tolist())
            # Keep only bin_cols present in train with matching pretty label
            allowed_cols = [c for c in bin_cols if col_pretty[c] in allowed_pretty]
            allowed_by_cat[_norm(cat)].update(allowed_cols)

        # Freeze
        category_allowed_attrs = {k: sorted(v) for k, v in allowed_by_cat.items()}
        return category_allowed_attrs, bin_cols

    # 2) Fallback: data‑driven prevalence within category
    for cat, group in train_df.groupby("categoryName"):
        allowed = []
        for col in bin_cols:
            vals = pd.to_numeric(group[col], errors="coerce").fillna(0)
            if (vals > 0).mean() >= 0.1:
                allowed.append(col)
        category_allowed_attrs[_norm(cat)] = allowed

    return category_allowed_attrs, bin_cols

