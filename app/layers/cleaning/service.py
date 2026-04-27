"""Cleaning Layer Service - Orquestrates data cleaning."""

import pandas as pd
from typing import Tuple, Dict

from app.layers.cleaning.functions.imputation import apply_imputation
from app.layers.cleaning.functions.scaling import apply_scaling
from app.layers.cleaning.functions.encoding import apply_encoding
from app.utils.logger import get_logger

logger = get_logger(__name__)


class CleaningService:
    """Orchestrates all cleaning operations."""

    def run(self, df: pd.DataFrame, imputation_strategy: str = "median",
           scaling_method: str = "standard", encoding_method: str = "label") -> Tuple[pd.DataFrame, Dict]:
        """
        Run full cleaning pipeline.

        Args:
            df: Input DataFrame
            imputation_strategy: 'mean', 'median', 'knn', 'mode'
            scaling_method: 'standard', 'minmax', 'robust'
            encoding_method: 'label' or 'onehot'

        Returns:
            (df_cleaned, log_dict)
        """
        logger.info(f"Starting cleaning pipeline: imputation={imputation_strategy}, scaling={scaling_method}, encoding={encoding_method}")

        df_copy = df.copy()
        log = {
            "steps_applied": [],
            "rows_before": len(df),
            "columns_before": len(df.columns),
            "details": {},
        }

        # Step 1: Imputation
        df_copy, impute_log = apply_imputation(df_copy, strategy=imputation_strategy)
        log["steps_applied"].append(f"Imputation ({imputation_strategy})")
        log["details"]["imputation"] = impute_log

        # Step 2: Scaling
        df_copy, scale_log = apply_scaling(df_copy, method=scaling_method)
        log["steps_applied"].append(f"Scaling ({scaling_method})")
        log["details"]["scaling"] = scale_log

        # Step 3: Encoding
        df_copy, encode_log = apply_encoding(df_copy, method=encoding_method)
        log["steps_applied"].append(f"Encoding ({encoding_method})")
        log["details"]["encoding"] = encode_log

        log["rows_after"] = len(df_copy)
        log["columns_after"] = len(df_copy.columns)

        logger.info(f"Cleaning complete: {len(df_copy.columns)} columns, {len(df_copy)} rows")
        return df_copy, log
