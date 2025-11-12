# ml/scenario_builder.py
# filepath: c:\Users\sarab\OneDrive\Desktop\final_stage\ml\scenario_builder.py

import pandas as pd
from typing import List, Dict, Any
from difflib import get_close_matches
from ml.category_dict import build_category_attribute_dict

class ScenarioBuilder:
    """
    Unified builder for scenarios with validated categories & attributes.
    """
    def __init__(self, catalog_csv: str = "./category_attributes_final.csv"):
        self.category_allowed, self.bin_cols = build_category_attribute_dict(
            "./data/train_df.parquet", catalog_csv
        )
        # full -> pretty (last segment)
        self.pretty_attr_map = {a: a.split("/")[-1] for a in self.bin_cols}
        # reverse map: several normalized pretty variants -> full path
        self.pretty_to_full = {}
        for full, pretty in self.pretty_attr_map.items():
            key = pretty.lower()
            self.pretty_to_full[key] = full
            # variant with spaces instead of underscores
            self.pretty_to_full[key.replace("_", " ")] = full
            # variant with hyphens replaced
            self.pretty_to_full[key.replace("_", "-")] = full
            # variant without accents/spaces normalization could be added later

    def _norm_cat(self, raw_category: str) -> str:
        return str(raw_category or "").strip().lower()

    def validate_category(self, raw_category: str) -> str:
        """Normalize and validate category against catalog."""
        norm = self._norm_cat(raw_category)
        if not norm:
            return None
        if norm in self.category_allowed:
            return norm

        # Fuzzy match
        matches = get_close_matches(norm, list(self.category_allowed.keys()), n=1, cutoff=0.6)
        return matches[0] if matches else None

    def validate_attributes(self, raw_attrs: List[str], category: str) -> List[str]:
        """
        Filter attributes: only return those in the catalog for this category.
        raw_attrs can be full paths (additionalInfo/...) or pretty names.
        """
        if not category:
            return []
        cat = self._norm_cat(category)
        if cat not in self.category_allowed:
            return []

        allowed_full = set(self.category_allowed[cat])
        validated = []
        for attr in (raw_attrs or []):
            if not attr:
                continue
            s = str(attr).strip()
            s_low = s.lower()

            # 1) full path provided
            if s in allowed_full:
                validated.append(s)
                continue
            # 2) pretty exact in mapping
            if s_low in self.pretty_to_full:
                full = self.pretty_to_full[s_low]
                if full in allowed_full and full not in validated:
                    validated.append(full)
                    continue
            # 3) normalize spaces/underscores/hyphens and try
            norm1 = s_low.replace(" ", "_")
            norm2 = s_low.replace("-", "_")
            for candidate in (norm1, norm2):
                if candidate in self.pretty_to_full:
                    full = self.pretty_to_full[candidate]
                    if full in allowed_full and full not in validated:
                        validated.append(full)
                        break
            else:
                # 4) fuzzy match against allowed pretty names
                allowed_pretty = [self.pretty_attr_map[a].lower() for a in allowed_full]
                close = get_close_matches(s_low.replace(" ", "_"), allowed_pretty, n=1, cutoff=0.7)
                if close:
                    # find corresponding full
                    for full, pretty in self.pretty_attr_map.items():
                        if pretty.lower() == close[0] and full in allowed_full and full not in validated:
                            validated.append(full)
                            break

        return validated

    def build_scenario(
        self,
        name: str,
        primary_category: str,
        strategy: str,
        attributes: List[str],
        secondary_categories: List[str] = None
    ) -> Dict[str, Any]:
        """Build a validated scenario with enforced catalog constraints."""
        primary_cat = self.validate_category(primary_category)
        if not primary_cat:
            return None  # Invalid primary category

        attrs_validated = self.validate_attributes(attributes, primary_cat)

        # Validate secondary categories: must exist and share >=1 attribute with primary
        secondary_cats = []
        primary_attrs = set(self.category_allowed.get(primary_cat, []))
        for sec_cat in (secondary_categories or []):
            validated_sec = self.validate_category(sec_cat)
            if not validated_sec or validated_sec == primary_cat:
                continue
            sec_attrs = set(self.category_allowed.get(validated_sec, []))
            # require at least one shared attribute to accept as related secondary
            if primary_attrs and sec_attrs and (primary_attrs & sec_attrs):
                secondary_cats.append(validated_sec)

        return {
            "name": name or "Sans nom",
            "primary_category": primary_cat,
            "secondary_categories": secondary_cats,
            "strategy": strategy or "—",
            "attributes": attrs_validated,
            "attributes_pretty": [self.pretty_attr_map.get(a, a.split("/")[-1]) for a in attrs_validated]
        }