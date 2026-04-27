"""Dataset profiling and statistics."""

import pandas as pd
import numpy as np
from typing import Dict


def profile_dataset(df: pd.DataFrame) -> Dict:
    """
    Generate comprehensive dataset profile.

    Returns:
        {
            "total_rows": int,
            "total_columns": int,
            "memory_usage_mb": float,
            "missing_data_pct": float,
            "duplicates_pct": float,
            "numeric_columns_count": int,
            "categorical_columns_count": int,
            "issues_detected": [...]
        }
    """
    issues = []

    # Memory usage
    memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

    # Missing data
    total_missing = df.isna().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (total_missing / total_cells) * 100

    if missing_pct > 20:
        issues.append(f"High missing data: {missing_pct:.1f}%")

    # Duplicates
    duplicate_rows = df.duplicated().sum()
    duplicates_pct = (duplicate_rows / len(df)) * 100

    if duplicates_pct > 5:
        issues.append(f"Duplicate rows detected: {duplicates_pct:.1f}%")

    # Column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Detect high cardinality categorical
    for col in categorical_cols:
        unique_pct = (df[col].nunique() / len(df)) * 100
        if unique_pct > 90:
            issues.append(f"High cardinality in '{col}': {unique_pct:.1f}%")

    # Detect low variance
    for col in numeric_cols:
        if df[col].std() == 0:
            issues.append(f"Zero variance in '{col}'")

    return {
        "total_rows": df.shape[0],
        "total_columns": df.shape[1],
        "memory_usage_mb": round(memory_mb, 2),
        "missing_data_pct": round(missing_pct, 2),
        "duplicates_pct": round(duplicates_pct, 2),
        "numeric_columns_count": len(numeric_cols),
        "categorical_columns_count": len(categorical_cols),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "issues_detected": issues,
    }
