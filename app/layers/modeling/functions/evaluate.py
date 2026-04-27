"""Evaluate model performance."""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, mean_squared_error, r2_score, mean_absolute_error
)
from typing import Dict, Any


def evaluate_model(y_test: pd.Series, y_pred: np.ndarray, y_pred_proba: np.ndarray = None,
                  target_type: str = "classification") -> Dict[str, Any]:
    """
    Evaluate model performance.

    Args:
        y_test: True labels/values
        y_pred: Predictions
        y_pred_proba: Probability predictions (for classification)
        target_type: "classification" or "regression"

    Returns:
        Dictionary with metrics
    """
    metrics = {}

    if target_type == "classification":
        # Basic metrics
        metrics["accuracy"] = round(accuracy_score(y_test, y_pred), 4)
        metrics["precision"] = round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4)
        metrics["recall"] = round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4)
        metrics["f1"] = round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4)

        # ROC-AUC (if probabilities available)
        if y_pred_proba is not None:
            try:
                if y_pred_proba.shape[1] == 2:  # Binary classification
                    metrics["roc_auc"] = round(roc_auc_score(y_test, y_pred_proba[:, 1]), 4)
                else:  # Multiclass
                    metrics["roc_auc"] = round(roc_auc_score(y_test, y_pred_proba, multi_class='ovr'), 4)
            except:
                metrics["roc_auc"] = None

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics["confusion_matrix"] = cm.tolist()

        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        metrics["classification_report"] = {k: v for k, v in report.items() if isinstance(v, dict)}

    else:  # Regression
        metrics["mse"] = round(mean_squared_error(y_test, y_pred), 4)
        metrics["rmse"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
        metrics["mae"] = round(mean_absolute_error(y_test, y_pred), 4)
        metrics["r2"] = round(r2_score(y_test, y_pred), 4)

    return metrics


def get_feature_importance(model: Any, feature_names: list) -> Dict[str, float]:
    """
    Extract feature importance from model.

    Args:
        model: Trained model
        feature_names: List of feature names

    Returns:
        Dictionary of feature importance scores
    """
    importance = {}

    # Tree-based models
    if hasattr(model, 'feature_importances_'):
        importance_scores = model.feature_importances_
        importance = dict(zip(feature_names, importance_scores))

    # Linear models
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        if coef.ndim > 1:
            coef = coef[0]
        importance = dict(zip(feature_names, np.abs(coef)))

    # Sort by importance
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return importance
