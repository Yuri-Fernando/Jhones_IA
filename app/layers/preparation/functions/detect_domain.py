"""Auto-detect domain/context from column names and target variable."""

import pandas as pd
from typing import Dict


def detect_domain(df: pd.DataFrame, target_col: str) -> Dict:
    """
    Detect domain/context (credit, sales, hr, generic) from dataset characteristics.

    Args:
        df: Input DataFrame
        target_col: Name of target column

    Returns:
        {
            "domain": "credit|sales|hr|generic",
            "confidence": float (0-1),
            "indicators": [list of reasons]
        }
    """
    target = target_col.lower()
    columns_lower = [col.lower() for col in df.columns]
    columns_str = " ".join(columns_lower)

    indicators = []
    domain_scores = {"credit": 0, "sales": 0, "hr": 0, "generic": 0}

    # CREDIT indicators
    credit_keywords = [
        "loan", "credit", "default", "payment", "interest", "debt", "score",
        "income", "employment", "age", "bank", "risk", "approval", "bad_loan"
    ]
    credit_hits = sum(1 for kw in credit_keywords if kw in columns_str or kw in target)
    if credit_hits > 0:
        domain_scores["credit"] += credit_hits
        if target in ["loan_status", "default", "bad_loan", "approved", "approval"]:
            domain_scores["credit"] += 3
        indicators.append(f"Credit: {credit_hits} keyword matches")

    # SALES indicators
    sales_keywords = [
        "sales", "revenue", "product", "quantity", "price", "discount", "category",
        "customer", "order", "purchase", "transaction", "amount", "units", "profit"
    ]
    sales_hits = sum(1 for kw in sales_keywords if kw in columns_str or kw in target)
    if sales_hits > 0:
        domain_scores["sales"] += sales_hits
        if target in ["revenue", "sales", "quantity", "units_sold", "sales_amount"]:
            domain_scores["sales"] += 3
        indicators.append(f"Sales: {sales_hits} keyword matches")

    # HR indicators
    hr_keywords = [
        "employee", "salary", "department", "attrition", "churn", "satisfaction",
        "performance", "tenure", "experience", "promotion", "turnover", "hr", "job",
        "years", "work"
    ]
    hr_hits = sum(1 for kw in hr_keywords if kw in columns_str or kw in target)
    if hr_hits > 0:
        domain_scores["hr"] += hr_hits
        if target in ["attrition", "churn", "turnover", "left"]:
            domain_scores["hr"] += 3
        indicators.append(f"HR: {hr_hits} keyword matches")

    # Determine domain
    best_domain = max(domain_scores, key=domain_scores.get)
    best_score = domain_scores[best_domain]
    total_score = sum(domain_scores.values())

    if best_score == 0:
        best_domain = "generic"
        confidence = 0.0
    else:
        confidence = round(best_score / max(total_score, 1), 2)

    return {
        "domain": best_domain,
        "confidence": confidence,
        "indicators": indicators,
        "scores": domain_scores,
    }
