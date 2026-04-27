"""Modeling Layer Service - Train and evaluate models."""

import pandas as pd
from typing import Dict, Any

from app.layers.modeling.functions.train_models import train_models
from app.layers.modeling.functions.evaluate import evaluate_model, get_feature_importance
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ModelingService:
    """Orchestrates model training and evaluation."""

    def run(self, df: pd.DataFrame, target_col: str, test_size: float = 0.2) -> Dict[str, Any]:
        """
        Run full modeling pipeline.

        Args:
            df: Input DataFrame with features and target
            target_col: Target column name
            test_size: Test set proportion

        Returns:
            results_dict with all metrics and models
        """
        logger.info(f"Starting modeling pipeline: target={target_col}")

        # Determine target type
        try:
            target_numeric = pd.to_numeric(df[target_col], errors='coerce')
            if target_numeric.nunique() <= 20 and target_numeric.dtype in ['int64', 'int32']:
                target_type = "classification"
            else:
                target_type = "regression"
        except:
            target_type = "classification"

        logger.info(f"Target type detected: {target_type}")

        # Train models
        results, X_test, y_test, y_pred, best_model = train_models(
            df, target_col, target_type=target_type, test_size=test_size
        )

        # Evaluate best model
        y_pred_proba = None
        if hasattr(best_model, 'predict_proba'):
            try:
                y_pred_proba = best_model.predict_proba(X_test)
            except:
                pass

        metrics = evaluate_model(y_test, y_pred, y_pred_proba=y_pred_proba, target_type=target_type)

        # Get feature importance
        feature_importance = get_feature_importance(best_model, X_test.columns.tolist())

        results.update({
            "target_type": target_type,
            "test_size": test_size,
            "X_test_shape": X_test.shape,
            "y_test_shape": y_test.shape,
            "metrics": metrics,
            "all_metrics": {results["best_model_name"]: metrics},
            "feature_importance": feature_importance,
        })

        logger.info(f"Modeling complete: best model={results['best_model_name']}, score={results['best_model_score']}")
        return results
