"""Train multiple models in parallel."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple, Dict, Any
import warnings

warnings.filterwarnings("ignore")


def train_models(df: pd.DataFrame, target_col: str, target_type: str = "classification",
                test_size: float = 0.2) -> Tuple[Dict[str, Any], pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Train multiple models and return results.

    Args:
        df: Input DataFrame with features and target
        target_col: Target column name
        target_type: "classification" or "regression"
        test_size: Test set proportion

    Returns:
        (results_dict, X_test, y_test, y_pred_best, best_model)
    """
    # Split data
    y = df[target_col]
    X = df.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=(y if target_type == "classification" else None)
    )

    results = {
        "models_trained": [],
        "model_scores": {},
        "best_model_name": None,
        "best_model_object": None,
        "X_test": X_test,
        "y_test": y_test,
        "all_models": {},
    }

    # Define models
    if target_type == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=100, random_state=42, verbose=0),
            "LightGBM": LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
        }
    else:  # regression
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "XGBoost": XGBRegressor(n_estimators=100, random_state=42, verbose=0),
            "LightGBM": LGBMRegressor(n_estimators=100, random_state=42, verbose=-1),
        }

    # Train models in parallel
    def train_model(name, model):
        try:
            model.fit(X_train, y_train)
            score = model.score(X_test, y_test)
            return name, model, score
        except Exception as e:
            print(f"Error training {name}: {e}")
            return name, None, 0.0

    best_score = -1
    best_model = None
    best_name = None

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(train_model, name, model): name for name, model in models.items()}

        for future in as_completed(futures):
            name, model, score = future.result()
            if model is not None:
                results["models_trained"].append(name)
                results["model_scores"][name] = round(score, 4)
                results["all_models"][name] = model

                if score > best_score:
                    best_score = score
                    best_model = model
                    best_name = name

    results["best_model_name"] = best_name
    results["best_model_object"] = best_model
    results["best_model_score"] = round(best_score, 4)

    # Get predictions from best model
    y_pred = best_model.predict(X_test)

    return results, X_test, y_test, y_pred, best_model
