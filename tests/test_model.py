import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data.generate_data import generate_synthetic_transactions
from src.data.preprocessor import FraudPreprocessor
from src.models.evaluate import find_optimal_threshold
from src.utils.logger import load_config


def test_preprocessor_fit_transform():
    config = load_config("config/config.yaml")
    df = generate_synthetic_transactions(num_samples=300, fraud_ratio=0.05, random_seed=42)

    preprocessor = FraudPreprocessor(config)
    X = preprocessor.fit_transform(df)

    assert isinstance(X, np.ndarray)
    assert X.shape[0] == 300
    assert X.shape[1] > 10
    assert len(preprocessor.feature_names_) == X.shape[1]


def test_optimal_threshold_search():
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_probs = np.array([0.05, 0.12, 0.20, 0.35, 0.40, 0.45, 0.65, 0.75, 0.88, 0.95])

    thresh, details = find_optimal_threshold(y_true, y_probs, method="f1_optimal")

    assert 0.05 <= thresh <= 0.95
    assert details["f1"] > 0.8
    assert details["recall"] >= 0.75
