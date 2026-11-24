import numpy as np
import pandas as pd
import pytest

from src.data.generate_data import generate_synthetic_transactions


def test_generate_synthetic_transactions_shape_and_columns():
    df = generate_synthetic_transactions(num_samples=200, fraud_ratio=0.05, random_seed=42)

    assert len(df) == 200
    expected_cols = [
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount",
        "transaction_type",
        "merchant_category",
        "channel",
        "location_country",
        "customer_home_country",
        "distance_from_home",
        "device_trust_score",
        "failed_attempts_last_24h",
        "account_balance_before",
        "account_age_days",
        "is_fraud",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column: {col}"

    assert df["is_fraud"].sum() == 10
    assert df["amount"].min() > 0
    assert df["device_trust_score"].between(0.0, 1.0).all()
    assert (df["failed_attempts_last_24h"] >= 0).all()
    assert df.isnull().sum().sum() == 0
