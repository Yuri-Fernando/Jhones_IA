"""Threshold simulation for classification models."""

import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from typing import Dict


def simulate_thresholds(y_test: pd.Series, y_pred_proba: np.ndarray, thresholds: list = None) -> Dict:
    """
    Simulate different classification thresholds.

    Args:
        y_test: True labels
        y_pred_proba: Prediction probabilities
        thresholds: List of thresholds to test (None = default range)

    Returns:
        {
            "threshold_metrics": {...},
            "best_threshold": float,
            "recommendation": str
        }
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.1).tolist()

    # Handle binary vs multiclass
    if y_pred_proba.shape[1] == 2:
        proba = y_pred_proba[:, 1]
    else:
        proba = y_pred_proba.max(axis=1)

    results = {}

    for threshold in thresholds:
        y_pred_threshold = (proba >= threshold).astype(int)

        cm = confusion_matrix(y_test, y_pred_threshold)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, cm[0, 0])

        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results[round(threshold, 2)] = {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "positive_predictions": int((y_pred_threshold == 1).sum()),
            "positive_ratio": round((y_pred_threshold == 1).sum() / len(y_pred_threshold), 4),
        }

    # Find best threshold (by F1)
    best_threshold = max(results, key=lambda x: results[x]["f1"])

    return {
        "threshold_metrics": results,
        "best_threshold": float(best_threshold),
        "best_metrics": results[best_threshold],
        "recommendation": f"Optimal threshold: {best_threshold} (F1={results[best_threshold]['f1']}, Precision={results[best_threshold]['precision']}, Recall={results[best_threshold]['recall']})",
    }
