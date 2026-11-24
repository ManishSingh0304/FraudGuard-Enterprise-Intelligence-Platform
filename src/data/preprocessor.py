from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.engineering import engineer_features
from src.utils.logger import setup_logger

logger = setup_logger("Preprocessor")


class FraudPreprocessor:
    """
    Production Preprocessing Pipeline for Fraud Detection.
    Handles feature engineering, scaling of continuous features,
    one-hot encoding of categoricals with unknown-category safety,
    and serialization.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        feat_cfg = config.get("features", {})
        
        self.raw_numerical = feat_cfg.get("raw_numerical", [])
        self.raw_categorical = feat_cfg.get("raw_categorical", [])
        self.engineered_features = feat_cfg.get("engineered_features", [])
        self.target_col = feat_cfg.get("target", "is_fraud")

        # Numerical features to scale = raw numerical + numerical engineered features
        self.all_numerical = self.raw_numerical + [
            f for f in self.engineered_features if f not in ["is_foreign_transaction", "is_weekend", "is_night_time", "high_risk_merchant"]
        ]
        
        # Binary engineered features can pass through or be scaled
        self.binary_features = [
            f for f in self.engineered_features if f in ["is_foreign_transaction", "is_weekend", "is_night_time", "high_risk_merchant"]
        ]

        self.pipeline: Optional[ColumnTransformer] = None
        self.feature_names_: List[str] = []
        self.is_fitted: bool = False

    def _build_column_transformer(self) -> ColumnTransformer:
        numeric_transformer = Pipeline(steps=[
            ("scaler", StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])

        # Binary features can just pass through as 0/1 integers
        transformer = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.all_numerical),
                ("cat", categorical_transformer, self.raw_categorical),
                ("bin", "passthrough", self.binary_features),
            ],
            remainder="drop",
        )
        return transformer

    def fit(self, df: pd.DataFrame) -> "FraudPreprocessor":
        """Fits the transformer on input data."""
        logger.info("Fitting preprocessing pipeline...")
        df_eng = engineer_features(df)

        self.pipeline = self._build_column_transformer()
        self.pipeline.fit(df_eng)
        self.is_fitted = True

        # Extract output feature names for explainability
        try:
            self.feature_names_ = list(self.pipeline.get_feature_names_out())
        except Exception:
            self.feature_names_ = [f"feat_{i}" for i in range(self.pipeline.transform(df_eng[:2]).shape[1])]

        logger.info(f"Preprocessor fitted successfully. Total transformed features: {len(self.feature_names_)}")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms input DataFrame into model-ready numpy array."""
        if not self.is_fitted or self.pipeline is None:
            raise RuntimeError("Preprocessor has not been fitted yet! Call fit() or load().")

        df_eng = engineer_features(df)
        return self.pipeline.transform(df_eng)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def save(self, filepath: Union[str, Path]) -> None:
        """Saves fitted preprocessor to disk."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Preprocessor artifact saved to: {path.resolve()}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "FraudPreprocessor":
        """Loads fitted preprocessor from disk."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Preprocessor artifact not found at: {path}")
        preprocessor = joblib.load(path)
        logger.info(f"Loaded preprocessor from: {path.resolve()}")
        return preprocessor
