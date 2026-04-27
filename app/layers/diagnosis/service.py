"""Diagnosis Layer Service - Analyzes data problems."""

import pandas as pd

from app.layers.diagnosis.functions.missing import analyze_missing
from app.layers.diagnosis.functions.outliers import detect_outliers_iqr
from app.layers.diagnosis.functions.profiling import profile_dataset
from app.layers.diagnosis.functions.schema_check import check_schema
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DiagnosisService:
    """Orchestrates all diagnosis functions and returns a unified result dict."""

    def run(self, df: pd.DataFrame) -> dict:
        """Run full dataset diagnosis.

        Args:
            df: Input DataFrame.

        Returns:
            dict with keys: missing, outliers, schema, profiling
        """
        logger.info(f"Running diagnosis on DataFrame shape={df.shape}")

        missing = analyze_missing(df)
        outliers = detect_outliers_iqr(df)
        schema = check_schema(df)
        profiling = profile_dataset(df)

        logger.info(
            f"Diagnosis complete: "
            f"missing_cols={len(missing['columns_with_missing'])}, "
            f"outlier_rows={outliers['total_outlier_rows']}, "
            f"duplicates={schema['duplicate_rows']}"
        )

        return {
            "missing": missing,
            "outliers": outliers,
            "schema": schema,
            "profiling": profiling,
        }
