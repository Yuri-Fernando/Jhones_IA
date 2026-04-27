"""
Universal Data Processor — Foundation for all layers.
Handles missing values, outliers, dtype normalization, duplicates.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import IsolationForest
from utils.logger import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """Universal data processor for all layers."""

    @staticmethod
    def handle_missing_values(
        df: pd.DataFrame, strategy: str = "mean", threshold_pct: float = 50.0
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Handle missing values in DataFrame.

        Args:
            df: Input DataFrame
            strategy: 'mean', 'median', 'forward_fill', 'knn', 'drop'
            threshold_pct: Drop columns with more than X% missing

        Returns:
            (cleaned_df, log_dict)
        """
        log = {
            "missing_cols_before": df.columns[df.isna().any()].tolist(),
            "missing_count_before": df.isna().sum().to_dict(),
            "dropped_cols": [],
            "imputation_strategy": strategy,
        }

        df_copy = df.copy()

        # Drop columns with high missing rate
        cols_to_drop = [col for col in df_copy.columns
                       if df_copy[col].isna().sum() / len(df_copy) > (threshold_pct / 100)]
        df_copy = df_copy.drop(columns=cols_to_drop)
        log["dropped_cols"] = cols_to_drop

        # Handle remaining missing values
        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_copy.select_dtypes(include=['object', 'category']).columns.tolist()

        if strategy == "mean" and numeric_cols:
            imputer = SimpleImputer(strategy="mean")
            df_copy[numeric_cols] = imputer.fit_transform(df_copy[numeric_cols])
        elif strategy == "median" and numeric_cols:
            imputer = SimpleImputer(strategy="median")
            df_copy[numeric_cols] = imputer.fit_transform(df_copy[numeric_cols])
        elif strategy == "knn" and numeric_cols:
            imputer = KNNImputer(n_neighbors=5)
            df_copy[numeric_cols] = imputer.fit_transform(df_copy[numeric_cols])
        elif strategy == "forward_fill":
            df_copy = df_copy.fillna(method="ffill").fillna(method="bfill")

        # Categorical: fill with mode
        for col in categorical_cols:
            if df_copy[col].isna().sum() > 0:
                df_copy[col] = df_copy[col].fillna(df_copy[col].mode()[0] if len(df_copy[col].mode()) > 0 else "unknown")

        log["missing_cols_after"] = df_copy.columns[df_copy.isna().any()].tolist()
        log["missing_count_after"] = df_copy.isna().sum().to_dict()

        logger.info(f"Missing values handled: {log['missing_count_before']} → {log['missing_count_after']}")
        return df_copy, log

    @staticmethod
    def detect_outliers(
        df: pd.DataFrame, method: str = "iqr", columns: List[str] = None
    ) -> Tuple[List[int], Dict]:
        """
        Detect outlier indices.

        Args:
            df: Input DataFrame
            method: 'iqr', 'zscore', 'isolation_forest'
            columns: Numeric columns to check (None = auto-detect)

        Returns:
            (outlier_indices, log_dict)
        """
        log = {"method": method, "outliers_by_col": {}, "total_outliers": 0}

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        outlier_indices = set()

        if method == "iqr":
            for col in columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower) | (df[col] > upper)].index.tolist()
                log["outliers_by_col"][col] = len(outliers)
                outlier_indices.update(outliers)

        elif method == "zscore":
            for col in columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = df[z_scores > 3].index.tolist()
                log["outliers_by_col"][col] = len(outliers)
                outlier_indices.update(outliers)

        elif method == "isolation_forest":
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            outlier_pred = iso_forest.fit_predict(df[columns])
            outliers = df[outlier_pred == -1].index.tolist()
            log["outliers_by_col"]["isolation_forest"] = len(outliers)
            outlier_indices.update(outliers)

        log["total_outliers"] = len(outlier_indices)
        logger.info(f"Outliers detected ({method}): {log['total_outliers']}")
        return list(outlier_indices), log

    @staticmethod
    def remove_outliers(df: pd.DataFrame, outlier_indices: List[int]) -> Tuple[pd.DataFrame, Dict]:
        """Remove outliers by index."""
        df_clean = df.drop(index=outlier_indices, errors='ignore')
        log = {
            "outliers_removed": len(outlier_indices),
            "rows_before": len(df),
            "rows_after": len(df_clean),
        }
        logger.info(f"Outliers removed: {log['outliers_removed']} rows")
        return df_clean, log

    @staticmethod
    def handle_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Remove duplicate rows."""
        duplicates = df.duplicated().sum()
        df_clean = df.drop_duplicates()
        log = {"duplicates_removed": duplicates, "rows_before": len(df), "rows_after": len(df_clean)}
        logger.info(f"Duplicates removed: {duplicates}")
        return df_clean, log

    @staticmethod
    def normalize_dtypes(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Normalize data types.
        - Convert numeric strings to numbers
        - Detect boolean columns
        """
        log = {"dtype_changes": {}}
        df_copy = df.copy()

        for col in df_copy.columns:
            original_dtype = str(df_copy[col].dtype)

            # Try numeric conversion
            if df_copy[col].dtype == "object":
                try:
                    numeric_col = pd.to_numeric(df_copy[col], errors='coerce')
                    if numeric_col.notna().sum() / len(numeric_col) > 0.8:  # 80% converted
                        df_copy[col] = numeric_col
                        log["dtype_changes"][col] = f"object → {df_copy[col].dtype}"
                        continue
                except:
                    pass

                # Detect boolean
                if set(df_copy[col].dropna().unique()).issubset({'yes', 'no', 'true', 'false', 'y', 'n', '1', '0', 1, 0, True, False}):
                    df_copy[col] = df_copy[col].map({'yes': 1, 'no': 0, 'true': 1, 'false': 0, 'y': 1, 'n': 0}).astype('Int8')
                    log["dtype_changes"][col] = f"object → int8 (bool)"

        logger.info(f"Dtypes normalized: {log['dtype_changes']}")
        return df_copy, log

    @staticmethod
    def detect_categorical_numeric(df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Detect which columns should be treated as categorical despite numeric type.

        Returns:
            {"categorical": [...], "numeric": [...]}
        """
        categorical = []
        numeric = []

        for col in df.columns:
            if df[col].dtype in ['object', 'category', 'string']:
                categorical.append(col)
            elif df[col].dtype in ['int64', 'int32', 'float64', 'float32']:
                # Check if it's actually categorical (few unique values)
                unique_ratio = df[col].nunique() / len(df)
                if unique_ratio < 0.05 and df[col].nunique() < 20:  # Few unique values
                    categorical.append(col)
                else:
                    numeric.append(col)

        logger.info(f"Detected: {len(categorical)} categorical, {len(numeric)} numeric")
        return {"categorical": categorical, "numeric": numeric}

    @staticmethod
    def detect_target_type(df: pd.DataFrame, target_col: str) -> str:
        """
        Detect if target is classification or regression.

        Returns:
            "classification_binary", "classification_multiclass", "regression"
        """
        target = df[target_col]
        unique_count = target.nunique()

        if target.dtype in ['object', 'category']:
            if unique_count == 2:
                return "classification_binary"
            else:
                return "classification_multiclass"
        elif target.dtype in ['int64', 'int32']:
            if unique_count <= 20:
                return "classification_multiclass"
            else:
                return "regression"
        else:  # float
            return "regression"

    @staticmethod
    def scale_numeric(df: pd.DataFrame, method: str = "standard",
                     columns: List[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Scale numeric columns.

        Args:
            df: Input DataFrame
            method: 'standard' or 'minmax'
            columns: Columns to scale (None = auto-detect numeric)

        Returns:
            (scaled_df, log_dict)
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        df_copy = df.copy()
        log = {"method": method, "columns_scaled": columns}

        if method == "standard":
            scaler = StandardScaler()
            df_copy[columns] = scaler.fit_transform(df_copy[columns])
        elif method == "minmax":
            scaler = MinMaxScaler()
            df_copy[columns] = scaler.fit_transform(df_copy[columns])

        logger.info(f"Scaled {len(columns)} numeric columns ({method})")
        return df_copy, log

    @staticmethod
    def encode_categorical(df: pd.DataFrame, columns: List[str] = None,
                          method: str = "onehot") -> Tuple[pd.DataFrame, Dict]:
        """
        Encode categorical columns.

        Args:
            df: Input DataFrame
            columns: Categorical columns (None = auto-detect)
            method: 'onehot' or 'label'

        Returns:
            (encoded_df, log_dict)
        """
        if columns is None:
            columns = df.select_dtypes(include=['object', 'category']).columns.tolist()

        df_copy = df.copy()
        log = {"method": method, "columns_encoded": columns, "new_columns": []}

        if method == "onehot":
            df_encoded = pd.get_dummies(df_copy[columns], drop_first=True)
            log["new_columns"] = df_encoded.columns.tolist()
            df_copy = pd.concat([df_copy.drop(columns=columns), df_encoded], axis=1)

        elif method == "label":
            for col in columns:
                le = LabelEncoder()
                df_copy[col] = le.fit_transform(df_copy[col].astype(str))

        logger.info(f"Encoded {len(columns)} categorical columns ({method})")
        return df_copy, log
