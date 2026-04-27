"""Check data schema (types, duplicates, consistency)."""

import pandas as pd
import numpy as np
from typing import Dict


def check_schema(df: pd.DataFrame) -> Dict:
    """
    Check data schema and consistency.

    Returns:
        {
            "dtypes_summary": {...},
            "duplicate_rows": int,
            "columns_info": {...},
            "numeric_summary": {...},
            "categorical_summary": {...}
        }
    """
    dtypes_summary = {col: str(dtype) for col, dtype in df.dtypes.items()}
    duplicate_rows = df.duplicated().sum()

    columns_info = {}
    for col in df.columns:
        columns_info[col] = {
            "dtype": str(df[col].dtype),
            "non_null": int(df[col].notna().sum()),
            "null": int(df[col].isna().sum()),
            "unique": int(df[col].nunique()),
        }

    # Numeric summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_summary = {}
    for col in numeric_cols:
        numeric_summary[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
            "median": float(df[col].median()),
        }

    # Categorical summary
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_summary = {}
    for col in categorical_cols:
        top_values = df[col].value_counts().head(5).to_dict()
        categorical_summary[col] = {
            "unique_count": int(df[col].nunique()),
            "top_values": {str(k): int(v) for k, v in top_values.items()},
        }

    return {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "dtypes_summary": dtypes_summary,
        "duplicate_rows": int(duplicate_rows),
        "columns_info": columns_info,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    }
