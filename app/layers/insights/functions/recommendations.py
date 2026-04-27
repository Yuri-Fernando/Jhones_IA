"""Domain-aware recommendations."""

import pandas as pd
from typing import Dict, List


def generate_recommendations(feature_importance: Dict[str, float], domain: str = "generic",
                            best_metric: float = None, threshold: float = None) -> Dict[str, List[str]]:
    """
    Generate actionable recommendations based on domain and feature importance.

    Args:
        feature_importance: Dictionary of feature names to importance scores
        domain: "credit", "sales", "hr", "generic"
        best_metric: Best model's metric score
        threshold: Optimal threshold (for classification)

    Returns:
        {
            "recommendations": [list of actionable recommendations],
            "cautions": [warnings/considerations],
            "next_steps": [what to do next]
        }
    """
    top_features = list(feature_importance.keys())[:5]
    recommendations = []
    cautions = []
    next_steps = []

    if domain == "credit":
        # Credit-specific recommendations
        if "score" in [f.lower() for f in top_features]:
            recommendations.append("Focus on credit score as primary decision factor. Consider higher credit requirements for risky segments.")

        if any("income" in f.lower() for f in top_features):
            recommendations.append("Income level is a strong indicator. Implement tiered lending based on income brackets.")
            recommendations.append("Monitor income stability - consider employment history in decisioning.")

        if any("debt" in f.lower() for f in top_features):
            recommendations.append("Debt-to-income ratio is critical. Set maximum thresholds per income tier.")

        if threshold:
            recommendations.append(f"Use decision threshold of {threshold} to optimize between approval rate and default risk.")

        cautions.append("Monitor model performance over time - credit behavior may shift with economic conditions.")
        cautions.append("Ensure compliance with fair lending regulations - audit model for demographic bias.")

        next_steps.append("Backtest model on historical defaults to validate predictions.")
        next_steps.append("Create early warning system for accounts trending toward default.")
        next_steps.append("Implement A/B testing of new lending policies based on model recommendations.")

    elif domain == "sales":
        # Sales-specific recommendations
        if any("category" in f.lower() or "product" in f.lower() for f in top_features):
            recommendations.append("Product category is key driver. Focus marketing/inventory on top-performing categories.")

        if any("discount" in f.lower() or "price" in f.lower() for f in top_features):
            recommendations.append("Pricing strategy matters. Test dynamic pricing to optimize revenue without hurting volume.")
            recommendations.append("Monitor discount elasticity - excessive discounts may train customers to wait for deals.")

        if any("customer" in f.lower() or "segment" in f.lower() for f in top_features):
            recommendations.append("Customer segmentation is important. Tailor offers and messaging per segment.")

        cautions.append("Sales patterns are seasonal - retrain model quarterly or after major promotions.")
        cautions.append("External factors (seasonality, competition, economy) significantly impact sales.")

        next_steps.append("Implement real-time monitoring of prediction accuracy by category.")
        next_steps.append("Create feedback loop: track actual vs predicted sales, identify misses.")
        next_steps.append("Develop scenario analysis tool for sales forecasting (best/worst case).")

    elif domain == "hr":
        # HR-specific recommendations
        if any("satisfaction" in f.lower() for f in top_features):
            recommendations.append("Employee satisfaction is critical retention factor. Invest in engagement initiatives.")
            recommendations.append("Monitor satisfaction trends monthly - address issues before they lead to turnover.")

        if any("tenure" in f.lower() or "years" in f.lower() for f in top_features):
            recommendations.append("Early tenure is risky period for attrition. Implement stronger onboarding/mentorship programs.")
            recommendations.append("Focus retention efforts on employees in 0-2 year range.")

        if any("promotion" in f.lower() for f in top_features):
            recommendations.append("Career development opportunities matter. Create clear promotion paths.")
            recommendations.append("Regular feedback and development conversations reduce turnover.")

        if any("department" in f.lower() for f in top_features):
            department_text = next((f for f in top_features if "department" in f.lower()), None)
            if department_text:
                recommendations.append(f"Monitor {department_text} - it's a risk factor for attrition. Consider targeted programs.")

        cautions.append("Model predictions should inform HR strategy, not replace human judgment.")
        cautions.append("Privacy: Handle employee data sensitively. Communicate transparently about analysis.")

        next_steps.append("Create targeted retention programs for high-risk segments.")
        next_steps.append("Implement exit surveys to validate model insights.")
        next_steps.append("Share insights with managers for proactive retention conversations.")

    else:  # generic
        recommendations.append(f"Top predictive features: {', '.join(top_features[:3])}")
        recommendations.append("Focus data collection and quality efforts on high-importance features.")
        recommendations.append("Explore interaction effects between top features for additional insights.")

        next_steps.append("Validate model predictions on holdout test set before deployment.")
        next_steps.append("Set up continuous monitoring of model performance in production.")
        next_steps.append("Plan quarterly retraining with fresh data to maintain accuracy.")

    # Universal recommendations
    if best_metric and best_metric < 0.70:
        cautions.append(f"Model accuracy ({best_metric:.1%}) is moderate. Use with caution and human review.")

    if best_metric and best_metric >= 0.85:
        recommendations.append("Model shows strong predictive power. Consider deployment with monitoring.")

    recommendations.append("All recommendations should be validated with domain experts and stakeholders.")

    return {
        "recommendations": recommendations,
        "cautions": cautions,
        "next_steps": next_steps,
        "domain": domain,
        "top_features": top_features,
    }
