"""Encoding categorical features."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from typing import Tuple, Dict


def apply_encoding(df: pd.DataFrame, method: str = "label") -> Tuple[pd.DataFrame, Dict]:
    """
    Encode categorical columns.

    Args:
        df: Input DataFrame
        method: 'label' or 'onehot'

    Returns:
        (df_encoded, log_dict)
    """
    df_copy = df.copy()
    categorical_cols = df_copy.select_dtypes(include=['object', 'category']).columns.tolist()

    log = {
        "method": method,
        "columns_encoded": categorical_cols,
        "encoding_info": {},
        "original_columns": len(df_copy.columns),
        "final_columns": 0,
    }

    if method == "label":
        for col in categorical_cols:
            le = LabelEncoder()
            df_copy[col] = le.fit_transform(df_copy[col].astype(str))
            log["encoding_info"][col] = {
                "unique_values": int(len(le.classes_)),
                "classes": list(le.classes_),
                "encoding": "label_encoded",
            }

    elif method == "onehot":
        df_encoded = pd.get_dummies(df_copy[categorical_cols], drop_first=True, dtype=int)
        for col in categorical_cols:
            log["encoding_info"][col] = {
                "unique_values": df_copy[col].nunique(),
                "new_columns_created": len([c for c in df_encoded.columns if col in c]),
                "encoding": "onehot",
            }

        df_copy = pd.concat(
            [df_copy.drop(columns=categorical_cols), df_encoded],
            axis=1
        )

    log["final_columns"] = len(df_copy.columns)
    return df_copy, log
