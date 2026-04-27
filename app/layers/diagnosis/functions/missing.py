"""Analyze missing values patterns."""

import pandas as pd
import numpy as np
from typing import Dict


def analyze_missing(df: pd.DataFrame) -> Dict:
    """
    Analyze missing values in dataset.

    Returns:
        {
            "columns_with_missing": [...],
            "missing_percentage_by_col": {...},
            "total_missing_rows": int,
            "total_missing_cells": int,
            "severity": "low|medium|high"
        }
    """
    missing_info = df.isna().sum()
    cols_with_missing = missing_info[missing_info > 0].index.tolist()
    total_missing = df.isna().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (total_missing / total_cells) * 100

    missing_pct_by_col = {
        col: round((df[col].isna().sum() / len(df)) * 100, 2)
        for col in cols_with_missing
    }

    # Rows with at least one missing value
    rows_with_missing = df.isna().any(axis=1).sum()

    # Determine severity
    if missing_pct < 5:
        severity = "low"
    elif missing_pct < 20:
        severity = "medium"
    else:
        severity = "high"

    return {
        "columns_with_missing": cols_with_missing,
        "missing_percentage_by_col": missing_pct_by_col,
        "total_missing_cells": int(total_missing),
        "total_missing_rows": int(rows_with_missing),
        "total_missing_percentage": round(missing_pct, 2),
        "severity": severity,
    }
