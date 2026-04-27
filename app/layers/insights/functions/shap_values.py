"""SHAP-based model explanations."""

import pandas as pd
import numpy as np
import shap
from typing import Dict, Any, List


def compute_shap_values(model: Any, X_test: pd.DataFrame, model_type: str = "classification") -> Dict[str, Any]:
    """
    Compute SHAP values for model interpretability.

    Args:
        model: Trained model
        X_test: Test features
        model_type: "classification" or "regression"

    Returns:
        {
            "shap_values": [...],
            "feature_importance": {...},
            "summary": {...}
        }
    """
    try:
        # Try TreeExplainer first (faster for tree models)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # Handle multiclass
        if isinstance(shap_values, list):
            shap_values = shap_values[0] if len(shap_values) > 0 else shap_values

    except Exception as e:
        # Fallback to KernelExplainer
        print(f"TreeExplainer failed: {e}, using KernelExplainer")
        explainer = shap.KernelExplainer(model.predict_proba if hasattr(model, 'predict_proba') else model.predict, X_test.iloc[:100])
        shap_values = explainer.shap_values(X_test)

        if isinstance(shap_values, list):
            shap_values = shap_values[0] if len(shap_values) > 0 else shap_values

    # Calculate feature importance (mean absolute SHAP values)
    feature_importance = {}
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    for i, col in enumerate(X_test.columns):
        feature_importance[col] = float(mean_abs_shap[i])

    # Sort by importance
    feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

    return {
        "shap_values": shap_values.tolist() if hasattr(shap_values, 'tolist') else shap_values,
        "feature_names": X_test.columns.tolist(),
        "feature_importance": {k: round(v, 4) for k, v in feature_importance.items()},
        "top_features": list(feature_importance.keys())[:10],
        "summary": {
            "mean_abs_shap": {k: round(v, 4) for k, v in list(feature_importance.items())[:5]}
        }
    }


def get_individual_explanation(model: Any, X_test: pd.DataFrame, row_index: int) -> Dict[str, Any]:
    """
    Get SHAP explanation for a single prediction.

    Args:
        model: Trained model
        X_test: Test features
        row_index: Index of row to explain

    Returns:
        Explanation dictionary
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test.iloc[[row_index]])

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        row_shap = shap_values[0]
        base_value = explainer.expected_value

        # Get feature contributions
        contributions = {}
        for i, col in enumerate(X_test.columns):
            contributions[col] = {
                "value": float(X_test.iloc[row_index, i]),
                "shap_value": float(row_shap[i]),
                "contribution_pct": round(float(row_shap[i]) / (np.abs(row_shap).sum() + 1e-6) * 100, 2),
            }

        # Sort by absolute contribution
        contributions = dict(sorted(contributions.items(),
                                   key=lambda x: abs(x[1]["shap_value"]),
                                   reverse=True))

        return {
            "base_value": float(base_value) if not isinstance(base_value, list) else float(base_value[0]),
            "feature_contributions": contributions,
            "top_positive": {k: v for k, v in list(contributions.items())[:3] if v["shap_value"] > 0},
            "top_negative": {k: v for k, v in list(contributions.items())[:3] if v["shap_value"] < 0},
        }

    except Exception as e:
        print(f"Error computing individual SHAP: {e}")
        return {"error": str(e)}
