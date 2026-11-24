from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: Optional[str] = Field(default="TXN_SAMPLE_001", description="Unique identifier for the transaction")
    customer_id: Optional[str] = Field(default="CUST_000123", description="Customer identifier")
    timestamp: Optional[str] = Field(default=None, description="ISO format or YYYY-MM-DD HH:MM:SS timestamp")
    amount: float = Field(..., gt=0, description="Transaction monetary value in standard currency")
    transaction_type: str = Field(
        default="PAYMENT",
        description="Type: PAYMENT, TRANSFER, CASH_OUT, DEBIT, POS_PURCHASE"
    )
    merchant_category: str = Field(
        default="grocery",
        description="Industry: grocery, food_dining, utilities, entertainment, electronics, travel, luxury_goods, gaming_gambling, crypto"
    )
    channel: str = Field(
        default="mobile_app",
        description="Channel: mobile_app, web, pos, atm"
    )
    location_country: str = Field(
        default="US",
        description="ISO 2-letter country code where transaction originated"
    )
    customer_home_country: str = Field(
        default="US",
        description="Customer residence ISO 2-letter country code"
    )
    distance_from_home: float = Field(
        default=5.2,
        ge=0,
        description="Estimated distance in kilometers between transaction location and customer residence"
    )
    device_trust_score: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Device reputation score (0.0 untrusted to 1.0 verified)"
    )
    failed_attempts_last_24h: int = Field(
        default=0,
        ge=0,
        description="Count of failed authentication attempts in the preceding 24 hours"
    )
    account_balance_before: float = Field(
        default=2500.0,
        ge=0,
        description="Available account balance prior to transaction execution"
    )
    account_age_days: int = Field(
        default=450,
        ge=0,
        description="Account tenure in days"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "transaction_id": "TXN_98712345",
                "customer_id": "CUST_004289",
                "timestamp": "2026-11-22 02:45:00",
                "amount": 2850.00,
                "transaction_type": "TRANSFER",
                "merchant_category": "crypto",
                "channel": "web",
                "location_country": "NG",
                "customer_home_country": "US",
                "distance_from_home": 9200.0,
                "device_trust_score": 0.15,
                "failed_attempts_last_24h": 3,
                "account_balance_before": 3100.00,
                "account_age_days": 18,
            }
        }


class PredictRequest(BaseModel):
    transaction: TransactionInput
    custom_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional custom probability threshold override"
    )


class BatchPredictRequest(BaseModel):
    transactions: List[TransactionInput]
    custom_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional custom probability threshold override"
    )


class PredictionResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float
    risk_score: int
    risk_tier: str
    recommended_action: str
    tier_color: str
    decision_threshold_used: float
    risk_factors: List[str]


class BatchPredictionSummary(BaseModel):
    total_transactions: int
    flagged_fraud: int
    flagged_fraud_percentage: float
    avg_fraud_probability: float
    risk_breakdown: Dict[str, int]


class BatchPredictionResponse(BaseModel):
    summary: BatchPredictionSummary
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    model_loaded: bool
    optimal_threshold: float


class ModelInfoResponse(BaseModel):
    model_name: str
    version: str
    optimal_threshold: float
    primary_metric: str
    test_pr_auc: Optional[float]
    test_roc_auc: Optional[float]
    test_f1: Optional[float]
    feature_count: int
    trained_at: Optional[str]
    risk_tiers: Dict[str, Any]
