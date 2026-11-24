import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from api.schemas import (
    BatchPredictionResponse,
    BatchPredictionSummary,
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    PredictRequest,
)
from src.models.predict import FraudPredictor
from src.utils.logger import setup_logger

logger = setup_logger("FastAPI")

predictor: Optional[FraudPredictor] = None


def get_predictor() -> FraudPredictor:
    """Returns singleton instance of FraudPredictor or loads on demand."""
    global predictor
    if predictor is None:
        try:
            predictor = FraudPredictor()
        except FileNotFoundError as e:
            logger.error(f"Cannot initialize predictor: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifacts have not been trained or loaded yet. Run training pipeline first.",
            )
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to initialize model on startup."""
    logger.info("Initializing FraudGuard ML Service...")
    try:
        get_predictor()
        logger.info("Model artifacts loaded successfully on startup.")
    except Exception as e:
        logger.warning(f"Model startup load skipped or failed (will attempt on request): {e}")
    yield
    logger.info("Shutting down FraudGuard ML Service.")


app = FastAPI(
    title="FraudGuard ML API",
    description="Enterprise-grade Real-Time Payment Fraud Detection and Risk Scoring Microservice",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Enable CORS for dashboards, external web clients, and frontend SPAs
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def root():
    return {
        "service": "FraudGuard ML API",
        "version": "1.0.0",
        "status": "online",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    """Service health and model availability check."""
    pred = None
    is_loaded = False
    thresh = 0.50

    try:
        pred = get_predictor()
        is_loaded = True
        thresh = pred.optimal_threshold
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if is_loaded else "degraded",
        service="FraudGuard ML API",
        version="1.0.0",
        model_loaded=is_loaded,
        optimal_threshold=thresh,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model Governance"])
def get_model_info():
    """Returns active model metadata, hyperparameters, metrics, and tuned threshold."""
    pred = get_predictor()
    meta = pred.metadata

    return ModelInfoResponse(
        model_name=meta.get("model_name", "Unknown"),
        version=meta.get("project", {}).get("version", "1.0.0"),
        optimal_threshold=pred.optimal_threshold,
        primary_metric=meta.get("primary_metric", "pr_auc"),
        test_pr_auc=meta.get("test_pr_auc"),
        test_roc_auc=meta.get("test_roc_auc"),
        test_f1=meta.get("test_f1"),
        feature_count=meta.get("feature_count", 0),
        trained_at=meta.get("trained_at"),
        risk_tiers=pred.risk_tiers,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_transaction(request: PredictRequest):
    """
    Evaluates a single financial transaction for fraud risk in real-time.
    Returns probability, 0-100 score, tier, action recommendation, and human-readable risk drivers.
    """
    pred = get_predictor()
    txn_data = request.transaction.model_dump()
    result = pred.predict_single(txn_data, custom_threshold=request.custom_threshold)
    return PredictionResponse(**result)


@app.post("/batch-predict", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(request: BatchPredictRequest):
    """
    Processes a batch of transactions and returns individual risk assessments alongside aggregate summary statistics.
    """
    if not request.transactions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Transaction batch cannot be empty.",
        )

    pred = get_predictor()
    records = [t.model_dump() for t in request.transactions]
    df = pd.DataFrame(records)

    results = pred.predict_batch(df, custom_threshold=request.custom_threshold)

    # Compute summary
    total = len(results)
    fraud_flags = sum(1 for r in results if r["is_fraud"])
    avg_prob = sum(r["fraud_probability"] for r in results) / max(1, total)

    risk_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for r in results:
        tier = r.get("risk_tier", "LOW")
        risk_counts[tier] = risk_counts.get(tier, 0) + 1

    summary = BatchPredictionSummary(
        total_transactions=total,
        flagged_fraud=fraud_flags,
        flagged_fraud_percentage=round((fraud_flags / total) * 100, 2),
        avg_fraud_probability=round(avg_prob, 4),
        risk_breakdown=risk_counts,
    )

    return BatchPredictionResponse(
        summary=summary,
        predictions=[PredictionResponse(**r) for r in results],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
