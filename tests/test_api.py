import pytest
from api.app import get_model_info, health_check, predict_batch, predict_transaction, root
from api.schemas import BatchPredictRequest, PredictRequest, TransactionInput


def test_api_root():
    res = root()
    assert res["status"] == "online"
    assert res["service"] == "FraudGuard ML API"


def test_api_health():
    res = health_check()
    assert res.service == "FraudGuard ML API"
    assert res.model_loaded is True
    assert 0.05 <= res.optimal_threshold <= 0.95


def test_api_model_info():
    res = get_model_info()
    assert res.primary_metric == "pr_auc"
    assert res.feature_count > 10
    assert res.optimal_threshold > 0


def test_api_predict():
    req = PredictRequest(
        transaction=TransactionInput(
            transaction_id="TXN_TEST_UNIT_01",
            amount=2500.0,
            transaction_type="TRANSFER",
            merchant_category="crypto",
            channel="web",
            location_country="NG",
            customer_home_country="US",
            distance_from_home=9500.0,
            device_trust_score=0.12,
            failed_attempts_last_24h=3,
            account_balance_before=2800.0,
            account_age_days=15,
        )
    )
    res = predict_transaction(req)
    assert res.transaction_id == "TXN_TEST_UNIT_01"
    assert res.is_fraud is True
    assert res.risk_score >= 80
    assert res.risk_tier == "CRITICAL"
    assert res.recommended_action == "DECLINE_AND_LOCK"
    assert len(res.risk_factors) >= 2


def test_api_batch_predict():
    req = BatchPredictRequest(
        transactions=[
            TransactionInput(
                transaction_id="TXN_LEGIT_1",
                amount=35.0,
                transaction_type="PAYMENT",
                merchant_category="grocery",
                channel="mobile_app",
                location_country="US",
                customer_home_country="US",
                distance_from_home=4.0,
                device_trust_score=0.95,
                failed_attempts_last_24h=0,
                account_balance_before=4200.0,
                account_age_days=650,
            ),
            TransactionInput(
                transaction_id="TXN_FRAUD_2",
                amount=3200.0,
                transaction_type="CASH_OUT",
                merchant_category="crypto",
                channel="atm",
                location_country="RU",
                customer_home_country="US",
                distance_from_home=8500.0,
                device_trust_score=0.05,
                failed_attempts_last_24h=4,
                account_balance_before=3400.0,
                account_age_days=20,
            ),
        ]
    )
    res = predict_batch(req)
    assert res.summary.total_transactions == 2
    assert len(res.predictions) == 2
    assert res.predictions[0].risk_score < res.predictions[1].risk_score
    assert res.predictions[0].is_fraud is False
    assert res.predictions[1].is_fraud is True
