"""Feature selection using multiple strategies."""

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, mutual_info_classif, mutual_info_regression
from typing import Tuple, Dict, List


def select_features(df: pd.DataFrame, target_col: str, target_type: str = "classification",
                   n_features: int = 20) -> Tuple[pd.DataFrame, Dict]:
    """
    Select best features using SelectKBest.

    Args:
        df: Input DataFrame (should be cleaned and engineered)
        target_col: Target column name
        target_type: "classification" or "regression"
        n_features: Number of features to keep (default 20)

    Returns:
        (df_selected, log_dict)
    """
    # Separate features and target
    y = df[target_col]
    X = df.drop(columns=[target_col])

    # Ensure all features are numeric
    X_numeric = X.select_dtypes(include=[np.number])

    log = {
        "original_features": len(X_numeric.columns),
        "selected_features": min(n_features, len(X_numeric.columns)),
        "target_type": target_type,
        "feature_importance": {},
    }

    # Choose scoring function
    if target_type == "classification":
        try:
            y_numeric = pd.factorize(y)[0]  # Convert to numeric if categorical
            selector = SelectKBest(score_func=f_classif,
                                  k=min(n_features, len(X_numeric.columns)))
        except:
            selector = SelectKBest(score_func=f_classif,
                                  k=min(n_features, len(X_numeric.columns)))
    else:  # regression
        selector = SelectKBest(score_func=f_regression,
                              k=min(n_features, len(X_numeric.columns)))

    # Fit selector
    X_selected = selector.fit_transform(X_numeric, y)
    selected_indices = selector.get_support(indices=True)
    selected_features = X_numeric.columns[selected_indices].tolist()

    # Feature importance scores
    scores = selector.scores_
    feature_importance = dict(zip(X_numeric.columns, scores))
    feature_importance_sorted = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

    log["feature_importance"] = {k: round(v, 4) for k, v in list(feature_importance_sorted.items())[:20]}
    log["selected_feature_names"] = selected_features

    # Create output dataframe
    df_selected = pd.DataFrame(X_selected, columns=selected_features)
    df_selected[target_col] = y.reset_index(drop=True)

    log["feature_importance_preview"] = {k: round(v, 4) for k, v in list(feature_importance_sorted.items())[:10]}

    return df_selected, log
