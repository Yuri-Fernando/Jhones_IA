"""Detect outliers using IQR method."""

import pandas as pd
import numpy as np
from typing import Dict


def detect_outliers_iqr(df: pd.DataFrame) -> Dict:
    """
    Detect outliers using Interquartile Range (IQR) method.

    Returns:
        {
            "outlier_columns": [...],
            "outliers_by_column": {...},
            "total_outlier_rows": int,
            "outlier_indices": [...],
            "severity": "low|medium|high"
        }
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_info = {}
    all_outlier_indices = set()

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()

        if outliers:
            outlier_info[col] = {
                "count": len(outliers),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "percentage": round((len(outliers) / len(df)) * 100, 2),
            }
            all_outlier_indices.update(outliers)

    outlier_columns = list(outlier_info.keys())
    total_outliers = len(all_outlier_indices)
    outlier_pct = (total_outliers / len(df)) * 100

    # Severity
    if outlier_pct < 2:
        severity = "low"
    elif outlier_pct < 10:
        severity = "medium"
    else:
        severity = "high"

    return {
        "outlier_columns": outlier_columns,
        "outliers_by_column": outlier_info,
        "total_outlier_rows": total_outliers,
        "outlier_percentage": round(outlier_pct, 2),
        "outlier_indices": sorted(list(all_outlier_indices)),
        "severity": severity,
    }
