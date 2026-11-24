import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from src.data.preprocessor import FraudPreprocessor
from src.features.engineering import extract_risk_reasons
from src.utils.logger import load_config, setup_logger

logger = setup_logger("Predictor")


class FraudPredictor:
    """
    Production Inference Engine for Fraud Detection.
    Loads persisted preprocessor, trained model, and metadata.
    Provides single and batch scoring with explainability and tiered risk actions.
    """

    def __init__(
        self,
        model_path: str = "models_artifacts/best_model.joblib",
        preprocessor_path: str = "models_artifacts/preprocessor.joblib",
        metadata_path: str = "models_artifacts/metadata.json",
    ):
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.metadata_path = Path(metadata_path)

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found at {self.model_path}. Train the model first.")
        if not self.preprocessor_path.is_file():
            raise FileNotFoundError(f"Preprocessor artifact not found at {self.preprocessor_path}.")

        logger.info(f"Loading model from {self.model_path}...")
        self.model = joblib.load(self.model_path)
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1

        logger.info(f"Loading preprocessor from {self.preprocessor_path}...")
        self.preprocessor: FraudPreprocessor = FraudPreprocessor.load(self.preprocessor_path)

        self.metadata = {}
        if self.metadata_path.is_file():
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        self.optimal_threshold = float(self.metadata.get("optimal_threshold", 0.50))
        self.risk_tiers = self.metadata.get("risk_tiers", {
            "low": {"max_threshold": 0.25, "action": "APPROVE", "color": "#28a745"},
            "medium": {"max_threshold": 0.60, "action": "STEP_UP_AUTH_2FA", "color": "#ffc107"},
            "high": {"max_threshold": 0.82, "action": "MANUAL_REVIEW", "color": "#fd7e14"},
            "critical": {"max_threshold": 1.00, "action": "DECLINE_AND_LOCK", "color": "#dc3545"},
        })
        logger.info(f"Inference Engine ready. Optimal decision threshold: {self.optimal_threshold:.3f}")

    def _classify_risk_tier(self, probability: float) -> Tuple[str, str, str]:
        """Maps probability to risk tier name, recommended action, and UI color."""
        if probability < self.risk_tiers["low"]["max_threshold"]:
            return "LOW", self.risk_tiers["low"]["action"], self.risk_tiers["low"]["color"]
        elif probability < self.risk_tiers["medium"]["max_threshold"]:
            return "MEDIUM", self.risk_tiers["medium"]["action"], self.risk_tiers["medium"]["color"]
        elif probability < self.risk_tiers["high"]["max_threshold"]:
            return "HIGH", self.risk_tiers["high"]["action"], self.risk_tiers["high"]["color"]
        else:
            return "CRITICAL", self.risk_tiers["critical"]["action"], self.risk_tiers["critical"]["color"]

    def predict_single(
        self,
        transaction: Dict[str, Any],
        custom_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Runs real-time prediction for a single transaction.
        Returns probability, binary flag, risk score (0-100), risk tier, action, and explainability factors.
        """
        df = pd.DataFrame([transaction])
        X = self.preprocessor.transform(df)

        prob = float(self.model.predict_proba(X)[0, 1])
        threshold = custom_threshold if custom_threshold is not None else self.optimal_threshold
        is_fraud = bool(prob >= threshold)
        risk_score = int(round(prob * 100))

        risk_tier, action, color = self._classify_risk_tier(prob)
        reasons = extract_risk_reasons(transaction, prob)

        txn_id = transaction.get("transaction_id", "N/A")

        return {
            "transaction_id": txn_id,
            "is_fraud": is_fraud,
            "fraud_probability": round(prob, 4),
            "risk_score": risk_score,
            "risk_tier": risk_tier,
            "recommended_action": action,
            "tier_color": color,
            "decision_threshold_used": round(threshold, 4),
            "risk_factors": reasons,
        }

    def predict_batch(
        self,
        transactions_df: pd.DataFrame,
        custom_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Scores a batch of transactions in a pandas DataFrame.
        """
        df = transactions_df.copy()
        X = self.preprocessor.transform(df)
        probs = self.model.predict_proba(X)[:, 1]

        threshold = custom_threshold if custom_threshold is not None else self.optimal_threshold
        results = []

        records = df.to_dict(orient="records")
        for i, row in enumerate(records):
            prob = float(probs[i])
            is_fraud = bool(prob >= threshold)
            risk_score = int(round(prob * 100))
            risk_tier, action, color = self._classify_risk_tier(prob)
            reasons = extract_risk_reasons(row, prob)
            txn_id = row.get("transaction_id", f"TXN_BATCH_{i+1:05d}")

            results.append({
                "transaction_id": txn_id,
                "is_fraud": is_fraud,
                "fraud_probability": round(prob, 4),
                "risk_score": risk_score,
                "risk_tier": risk_tier,
                "recommended_action": action,
                "tier_color": color,
                "decision_threshold_used": round(threshold, 4),
                "risk_factors": reasons,
            })

        return results
