"""Scaling numeric features."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Tuple, Dict


def apply_scaling(df: pd.DataFrame, method: str = "standard") -> Tuple[pd.DataFrame, Dict]:
    """
    Apply scaling to numeric columns.

    Args:
        df: Input DataFrame
        method: 'standard', 'minmax', 'robust'

    Returns:
        (df_scaled, log_dict)
    """
    df_copy = df.copy()
    numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()

    log = {
        "method": method,
        "columns_scaled": numeric_cols,
        "scaling_stats": {},
    }

    if method == "standard":
        scaler = StandardScaler()
        df_copy[numeric_cols] = scaler.fit_transform(df_copy[numeric_cols])
        for i, col in enumerate(numeric_cols):
            log["scaling_stats"][col] = {
                "mean": float(scaler.mean_[i]),
                "std": float(scaler.scale_[i]),
            }

    elif method == "minmax":
        scaler = MinMaxScaler()
        df_copy[numeric_cols] = scaler.fit_transform(df_copy[numeric_cols])
        for i, col in enumerate(numeric_cols):
            log["scaling_stats"][col] = {
                "min": float(scaler.data_min_[i]),
                "max": float(scaler.data_max_[i]),
            }

    elif method == "robust":
        scaler = RobustScaler()
        df_copy[numeric_cols] = scaler.fit_transform(df_copy[numeric_cols])

    return df_copy, log
