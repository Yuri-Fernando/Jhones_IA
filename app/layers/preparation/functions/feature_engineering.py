"""Domain-aware feature engineering."""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List


def create_features(df: pd.DataFrame, target_col: str, domain: str = "generic") -> Tuple[pd.DataFrame, Dict]:
    """
    Create domain-specific features.

    Args:
        df: Input DataFrame (should be cleaned)
        target_col: Target column name
        domain: "credit", "sales", "hr", "generic"

    Returns:
        (df_with_features, log_dict)
    """
    df_copy = df.copy()
    features_created = []
    columns_lower = {col.lower(): col for col in df_copy.columns}

    log = {
        "domain": domain,
        "features_created": [],
        "features_dropped": [],
    }

    # ==================== CREDIT DOMAIN ====================
    if domain == "credit":
        # Age groups
        if "age" in columns_lower:
            col = columns_lower["age"]
            df_copy[f"{col}_group"] = pd.cut(df_copy[col], bins=[0, 25, 35, 45, 55, 65, 100],
                                             labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"])
            features_created.append(f"{col}_group")

        # Income buckets
        if "income" in columns_lower:
            col = columns_lower["income"]
            df_copy[f"{col}_bucket"] = pd.qcut(df_copy[col], q=4, labels=["Low", "Medium", "High", "Very High"], duplicates='drop')
            features_created.append(f"{col}_bucket")

        # Debt to income ratio (if both exist)
        if "income" in columns_lower and any(k in columns_lower for k in ["loan", "debt", "amount"]):
            income_col = columns_lower["income"]
            debt_col = next((columns_lower[k] for k in ["loan", "debt", "amount"] if k in columns_lower), None)
            if debt_col:
                df_copy["debt_to_income_ratio"] = df_copy[debt_col] / (df_copy[income_col] + 1)
                features_created.append("debt_to_income_ratio")

        # Credit score percentile
        if "credit_score" in columns_lower or "score" in columns_lower:
            score_col = columns_lower.get("credit_score") or columns_lower.get("score")
            df_copy[f"{score_col}_percentile"] = df_copy[score_col].rank(pct=True) * 100
            features_created.append(f"{score_col}_percentile")

    # ==================== SALES DOMAIN ====================
    elif domain == "sales":
        # Price categories
        if "price" in columns_lower:
            col = columns_lower["price"]
            df_copy[f"{col}_tier"] = pd.qcut(df_copy[col], q=3, labels=["Budget", "Standard", "Premium"], duplicates='drop')
            features_created.append(f"{col}_tier")

        # Discount impact
        if "discount" in columns_lower:
            col = columns_lower["discount"]
            df_copy[f"{col}_applied"] = (df_copy[col] > 0).astype(int)
            features_created.append(f"{col}_applied")

        # Revenue per unit
        if "revenue" in columns_lower and "quantity" in columns_lower:
            rev_col = columns_lower["revenue"]
            qty_col = columns_lower["quantity"]
            df_copy["revenue_per_unit"] = df_copy[rev_col] / (df_copy[qty_col] + 1)
            features_created.append("revenue_per_unit")

        # Category encoding (if exists)
        if "category" in columns_lower:
            cat_col = columns_lower["category"]
            top_categories = df_copy[cat_col].value_counts().head(5).index.tolist()
            df_copy[f"{cat_col}_is_top"] = df_copy[cat_col].isin(top_categories).astype(int)
            features_created.append(f"{cat_col}_is_top")

    # ==================== HR DOMAIN ====================
    elif domain == "hr":
        # Tenure categories
        if any(k in columns_lower for k in ["tenure", "years_at_company", "years_employed"]):
            tenure_col = next((columns_lower[k] for k in ["tenure", "years_at_company", "years_employed"] if k in columns_lower))
            df_copy[f"{tenure_col}_bucket"] = pd.cut(df_copy[tenure_col], bins=[0, 1, 3, 5, 10, 100],
                                                     labels=["<1yr", "1-3yr", "3-5yr", "5-10yr", "10+yr"])
            features_created.append(f"{tenure_col}_bucket")

        # Satisfaction risk
        if "satisfaction_level" in columns_lower or "satisfaction" in columns_lower:
            sat_col = next((columns_lower[k] for k in ["satisfaction_level", "satisfaction"] if k in columns_lower))
            df_copy[f"{sat_col}_is_low"] = (df_copy[sat_col] < 0.5).astype(int)
            features_created.append(f"{sat_col}_is_low")

        # Promotion recency
        if "promotion_last_5years" in columns_lower:
            col = columns_lower["promotion_last_5years"]
            df_copy[f"{col}_yes"] = df_copy[col].astype(int)
            features_created.append(f"{col}_yes")

        # Department encoding (if categorical)
        if "department" in columns_lower:
            dept_col = columns_lower["department"]
            df_copy = pd.get_dummies(df_copy, columns=[dept_col], prefix="dept", drop_first=True, dtype=int)
            dept_features = [col for col in df_copy.columns if col.startswith("dept_")]
            features_created.extend(dept_features)

    # ==================== GENERIC DOMAIN ====================
    # Always create correlation-based ratio features
    numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 2:
        # Create interaction terms for top 3 correlated with target (if target is numeric)
        if target_col in df_copy.columns:
            try:
                target_numeric = pd.to_numeric(df_copy[target_col], errors='coerce')
                if not target_numeric.isna().all():
                    correlations = target_numeric.corr(df_copy[[c for c in numeric_cols if c != target_col]].apply(pd.to_numeric, errors='coerce'))
                    top_features = correlations.abs().nlargest(3).index.tolist()

                    for i in range(len(top_features) - 1):
                        feat1 = top_features[i]
                        feat2 = top_features[i + 1]
                        new_name = f"{feat1}_x_{feat2}"
                        df_copy[new_name] = df_copy[feat1] * df_copy[feat2]
                        features_created.append(new_name)
            except:
                pass

    log["features_created"] = features_created
    log["total_features_created"] = len(features_created)
    log["original_columns"] = len(df.columns)
    log["final_columns"] = len(df_copy.columns)

    return df_copy, log
