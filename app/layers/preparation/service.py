"""Preparation Layer Service - Feature engineering and selection."""

import pandas as pd
from typing import Tuple, Dict

from app.layers.preparation.functions.detect_domain import detect_domain
from app.layers.preparation.functions.feature_engineering import create_features
from app.layers.preparation.functions.feature_selection import select_features
from app.utils.logger import get_logger

logger = get_logger(__name__)


class PreparationService:
    """Orchestrates feature engineering and selection."""

    def run(self, df: pd.DataFrame, target_col: str, n_features: int = 20) -> Tuple[pd.DataFrame, Dict]:
        """
        Run full preparation pipeline.

        Args:
            df: Input DataFrame (should be cleaned)
            target_col: Target column name
            n_features: Number of features to keep

        Returns:
            (df_prepared, log_dict)
        """
        logger.info(f"Starting preparation pipeline: target={target_col}, target_features={n_features}")

        log = {
            "steps_applied": [],
            "domain_detection": {},
            "feature_engineering": {},
            "feature_selection": {},
            "feature_importance_preview": {},
        }

        # Step 1: Detect domain
        domain_result = detect_domain(df, target_col)
        log["domain_detection"] = domain_result
        log["steps_applied"].append(f"Domain detection: {domain_result['domain']} (confidence={domain_result['confidence']})")
        log["domain"] = domain_result["domain"]

        # Step 2: Feature engineering
        df_engineered, fe_log = create_features(df, target_col, domain=domain_result["domain"])
        log["feature_engineering"] = fe_log
        log["steps_applied"].append(f"Feature engineering: created {len(fe_log['features_created'])} features")
        log["features_created"] = fe_log["features_created"]

        # Step 3: Feature selection
        # Determine target type
        try:
            target_numeric = pd.to_numeric(df_engineered[target_col], errors='coerce')
            if target_numeric.nunique() <= 20 and target_numeric.dtype in ['int64', 'int32']:
                target_type = "classification"
            else:
                target_type = "regression"
        except:
            target_type = "classification"

        df_selected, fs_log = select_features(df_engineered, target_col, target_type=target_type, n_features=n_features)
        log["feature_selection"] = fs_log
        log["steps_applied"].append(f"Feature selection: kept {fs_log['selected_features']} best features")
        log["features_selected"] = fs_log.get("selected_feature_names", [])
        log["feature_importance_preview"] = fs_log.get("feature_importance_preview", {})

        logger.info(f"Preparation complete: {len(df_selected.columns)} features (target + {len(df_selected.columns) - 1})")
        return df_selected, log
