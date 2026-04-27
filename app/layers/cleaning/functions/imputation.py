"""Imputation strategies for missing values."""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from typing import Tuple, Dict


def apply_imputation(df: pd.DataFrame, strategy: str = "mean") -> Tuple[pd.DataFrame, Dict]:
    """
    Apply imputation strategy to handle missing values.

    Args:
        df: Input DataFrame
        strategy: 'mean', 'median', 'knn', 'mode'

    Returns:
        (df_imputed, log_dict)
    """
    df_copy = df.copy()
    log = {
        "strategy": strategy,
        "columns_imputed": {},
        "rows_before": len(df),
        "rows_after": len(df_copy),
    }

    numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_copy.select_dtypes(include=['object', 'category']).columns.tolist()

    # Numeric imputation
    if numeric_cols:
        if strategy == "mean":
            imputer = SimpleImputer(strategy="mean")
            df_copy[numeric_cols] = imputer.fit_transform(df_copy[numeric_cols])
        elif strategy == "median":
            imputer = SimpleImputer(strategy="median")
            df_copy[numeric_cols] = imputer.fit_transform(df_copy[numeric_cols])
        elif strategy == "knn":
            imputer = KNNImputer(n_neighbors=5, weights="distance")
            df_copy[numeric_cols] = imputer.fit_transform(df_copy[numeric_cols])

        for col in numeric_cols:
            if df[col].isna().sum() > 0:
                log["columns_imputed"][col] = {
                    "missing_before": int(df[col].isna().sum()),
                    "missing_after": int(df_copy[col].isna().sum()),
                    "strategy_used": strategy,
                }

    # Categorical imputation (mode)
    for col in categorical_cols:
        if df_copy[col].isna().sum() > 0:
            mode_val = df_copy[col].mode()
            fill_val = mode_val[0] if len(mode_val) > 0 else "unknown"
            df_copy[col] = df_copy[col].fillna(fill_val)

            log["columns_imputed"][col] = {
                "missing_before": int(df[col].isna().sum()),
                "missing_after": int(df_copy[col].isna().sum()),
                "strategy_used": "mode",
                "fill_value": fill_val,
            }

    return df_copy, log
