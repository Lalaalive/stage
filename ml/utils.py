# ml/utils.py

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional
from functools import wraps

# =========================================================
# 0. Timing Utilities
# =========================================================

def timeit(func):
    """
    Decorator to measure the execution time of functions.
    Usage:
        @timeit
        def my_function(...):
            ...
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"[TIMER] {func.__name__} executed in {end - start:.2f}s")
        return result
    return wrapper


class Timer:
    """
    Context manager for measuring execution time of code blocks.
    Usage:
        with Timer("XGBoost training"):
            train_model()
    """
    def __init__(self, name: str = "Block"):
        self.name = name
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        print(f"[TIMER] Starting: {self.name}")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        elapsed = time.time() - self.start_time
        print(f"[TIMER] {self.name} finished in {elapsed:.2f}s")


# =========================================================
# 1. File I/O Helpers
# =========================================================

def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    if path:
        os.makedirs(path, exist_ok=True)


def save_json(data: Dict[str, Any], filepath: str, indent: int = 2):
    """Save dictionary as JSON file."""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(filepath: str) -> Dict[str, Any]:
    """Load dictionary from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataframe(df: pd.DataFrame, path: str):
    """Save DataFrame as CSV or Parquet depending on extension."""
    ensure_dir(os.path.dirname(path))
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext == ".parquet":
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def load_dataframe(path: str) -> pd.DataFrame:
    """Load DataFrame from CSV or Parquet file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    elif ext == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


# =========================================================
# 2. Attribute & Business Helpers
# =========================================================

def make_gps_string(lat: float, lng: float) -> str:
    """Return GPS key 'lat,lng' with 5 decimal precision."""
    if pd.isna(lat) or pd.isna(lng):
        return ""
    return f"{lat:.5f},{lng:.5f}"


def make_biz_key_frame(df: pd.DataFrame) -> pd.Series:
    """
    Construct a unique key for each business, preferring URL > GPS > title|postalCode.
    """
    if "url" in df.columns:
        url = df["url"].fillna("").astype(str).str.strip()
        if url.ne("").any():
            return url

    if "location/lat" in df.columns and "location/lng" in df.columns:
        gps = df.apply(lambda r: make_gps_string(r.get("location/lat", np.nan),
                                                r.get("location/lng", np.nan)), axis=1)
        fallback = (
            df.get("title", pd.Series([""], index=df.index)).astype(str).str.strip()
            + "|" +
            df.get("postalCode", pd.Series([""], index=df.index)).astype(str)
        )
        return pd.Series(np.where(gps != "", gps, fallback), index=df.index)

    t = df.get("title", pd.Series([""], index=df.index)).astype(str).str.strip()
    pc = df.get("postalCode", pd.Series([""], index=df.index)).astype(str).str.upper().str.strip()
    return t + "|" + pc


# =========================================================
# 3. Column Cleaning Utilities
# =========================================================

def convert_object_columns_to_float(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Convert object-type columns to float (useful for attribute columns that may contain '0.5' or NaN).
    """
    columns = columns or df.select_dtypes(include="object").columns.tolist()
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def detect_binary_columns(df: pd.DataFrame, prefix_list: Optional[List[str]] = None) -> List[str]:
    """
    Return columns that represent binary attributes.
    You can specify a list of prefixes to filter more precisely.
    """
    if prefix_list:
        return [c for c in df.columns if any(c.startswith(p) for p in prefix_list)]
    else:
        bin_cols = []
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 3 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                bin_cols.append(col)
        return bin_cols


# =========================================================
# 4. Misc Helpers
# =========================================================

def set_seed(seed: int = 42):
    """Set numpy & torch random seeds."""
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def print_section(title: str):
    """Nicely format section headers in logs."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# # =========================================================
# # 5. CLI Test (Optional)
# # =========================================================

# if __name__ == "__main__":
#     print_section("Utils Test")

#     @timeit
#     def fake_slow_function():
#         time.sleep(1.2)
#         return "done"

#     print(fake_slow_function())

#     with Timer("Manual sleep"):
#         time.sleep(1.5)

#     df = pd.DataFrame({
#         "title": ["Biz A", "Biz B"],
#         "location/lat": [45.5, np.nan],
#         "location/lng": [-73.56, np.nan],
#         "postalCode": ["H2X", "H3Y"]
#     })
#     print(make_biz_key_frame(df))

#     d = {"a": 1, "b": 2}
#     save_json(d, "tmp/test.json")
#     print(load_json("tmp/test.json"))



"""
File I/O: Keeps all your saves/loads centralized — no more repeated os.makedirs.

Attribute & Business helpers: For GPS key & biz_key generation (you already use these in your pipelines).

Column utilities: You’ve been using these for converting types in preprocessing.

Misc: set_seed and print_section are small but useful touches for reproducibility and cleaner logs.
"""