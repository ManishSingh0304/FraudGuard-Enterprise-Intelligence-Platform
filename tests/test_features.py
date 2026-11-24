import pandas as pd
import pytest

from src.features.engineering import engineer_features, extract_risk_reasons


def test_engineer_features():
    raw_data = {
        "timestamp": ["2026-11-22 03:15:00", "2026-11-22 14:30:00"],
        "amount": [900.0, 50.0],
        "account_balance_before": [1000.0, 5000.0],
        "account_age_days": [30, 800],
        "location_country": ["NG", "US"],
        "customer_home_country": ["US", "US"],
        "failed_attempts_last_24h": [3, 0],
        "device_trust_score": [0.1, 0.95],
        "merchant_category": ["crypto", "grocery"],
    }
    df = pd.DataFrame(raw_data)
    df_eng = engineer_features(df)

    # Check temporal features
    assert df_eng.loc[0, "hour_of_day"] == 3
    assert df_eng.loc[0, "is_night_time"] == 1
    assert df_eng.loc[1, "hour_of_day"] == 14
    assert df_eng.loc[1, "is_night_time"] == 0

    # Check foreign country flag
    assert df_eng.loc[0, "is_foreign_transaction"] == 1
    assert df_eng.loc[1, "is_foreign_transaction"] == 0

    # Check balance impact ratio
    assert df_eng.loc[0, "balance_impact_ratio"] > 0.8
    assert df_eng.loc[1, "balance_impact_ratio"] < 0.1

    # Check high risk merchant flag
    assert df_eng.loc[0, "high_risk_merchant"] == 1
    assert df_eng.loc[1, "high_risk_merchant"] == 0


def test_extract_risk_reasons():
    row_fraud = {
        "amount": 2500.0,
        "account_balance_before": 2800.0,
        "distance_from_home": 5000.0,
        "device_trust_score": 0.1,
        "failed_attempts_last_24h": 3,
        "merchant_category": "crypto",
        "location_country": "NG",
        "customer_home_country": "US",
        "transaction_type": "TRANSFER",
        "hour_of_day": 3,
    }
    reasons = extract_risk_reasons(row_fraud, prob=0.92)
    assert len(reasons) >= 3
    reasons_text = " ".join(reasons).lower()
    assert "balance" in reasons_text
    assert "distance" in reasons_text or "geographic" in reasons_text
    assert "crypto" in reasons_text or "failed" in reasons_text
