"""Insights Layer Service - Generate insights and recommendations."""

import pandas as pd
import numpy as np
from typing import Dict, Any

from app.layers.insights.functions.shap_values import compute_shap_values, get_individual_explanation
from app.layers.insights.functions.threshold_simulation import simulate_thresholds
from app.layers.insights.functions.recommendations import generate_recommendations
from app.utils.logger import get_logger

logger = get_logger(__name__)


class InsightsService:
    """Orchestrates insight generation."""

    def run(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series, domain: str = "generic",
           model_type: str = "") -> Dict[str, Any]:
        """
        Run full insights pipeline.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            domain: Domain context ("credit", "sales", "hr", "generic")
            model_type: Type of model (name)

        Returns:
            results_dict with insights
        """
        logger.info(f"Starting insights pipeline: domain={domain}, model={model_type}")

        results = {
            "domain": domain,
            "model_type": model_type,
            "shap_summary": {},
            "individual_explanations": [],
            "threshold_analysis": {},
            "recommendations": {},
        }

        # Compute SHAP values
        try:
            shap_result = compute_shap_values(model, X_test)
            results["shap_summary"] = shap_result["summary"]
            results["feature_importance_shap"] = shap_result["feature_importance"]
            results["top_features"] = shap_result["top_features"]
            logger.info("SHAP values computed successfully")
        except Exception as e:
            logger.warning(f"SHAP computation failed: {e}")
            results["shap_summary"] = {"error": str(e)}

        # Threshold simulation (for classification)
        try:
            y_pred_proba = None
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)

            if y_pred_proba is not None:
                threshold_result = simulate_thresholds(y_test, y_pred_proba)
                results["threshold_analysis"] = threshold_result
                logger.info(f"Threshold analysis: optimal={threshold_result['best_threshold']}")
        except Exception as e:
            logger.warning(f"Threshold analysis failed: {e}")

        # Get individual explanations (top 5 samples)
        try:
            for idx in range(min(5, len(X_test))):
                explanation = get_individual_explanation(model, X_test, idx)
                results["individual_explanations"].append({
                    "sample_index": idx,
                    "explanation": explanation,
                })
            logger.info(f"Generated {len(results['individual_explanations'])} individual explanations")
        except Exception as e:
            logger.warning(f"Individual explanations failed: {e}")

        # Generate recommendations
        try:
            feature_imp = results.get("feature_importance_shap", {})
            best_metric = None
            threshold = results["threshold_analysis"].get("best_threshold") if results["threshold_analysis"] else None

            rec_result = generate_recommendations(feature_imp, domain=domain, best_metric=best_metric, threshold=threshold)
            results["recommendations"] = rec_result
            logger.info(f"Generated {len(rec_result['recommendations'])} recommendations")
        except Exception as e:
            logger.warning(f"Recommendations failed: {e}")

        return results
