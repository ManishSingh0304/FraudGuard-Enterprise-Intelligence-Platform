import argparse
import datetime
import json
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.data.generate_data import generate_synthetic_transactions
from src.data.preprocessor import FraudPreprocessor
from src.models.evaluate import evaluate_model
from src.utils.logger import load_config, setup_logger

logger = setup_logger("ModelTrainer")


def instantiate_model(model_name: str, params: Dict[str, Any]):
    """Instantiates model from name and hyperparameter dictionary."""
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params)
    elif model_name == "random_forest":
        return RandomForestClassifier(**params)
    elif model_name == "logistic_regression":
        return LogisticRegression(**params)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")


def train_pipeline(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Executes the complete machine learning training pipeline:
    1. Loads or generates raw data
    2. Performs stratified train/test split
    3. Fits preprocessor without data leakage
    4. Evaluates candidate models via cross-validation
    5. Trains and tunes champion model
    6. Saves production model artifacts and metrics
    """
    config = load_config(config_path)
    paths = config.get("paths", {})
    raw_path = paths.get("raw_data", "data/raw/transactions.csv")
    model_art_path = paths.get("model_artifact", "models_artifacts/best_model.joblib")
    prep_art_path = paths.get("preprocessor_artifact", "models_artifacts/preprocessor.joblib")
    meta_art_path = paths.get("metadata_artifact", "models_artifacts/metadata.json")
    metrics_art_path = paths.get("metrics_artifact", "models_artifacts/metrics.json")

    # 1. Load or synthesize data
    raw_file = Path(raw_path)
    if not raw_file.is_file():
        logger.info(f"Raw data file not found at {raw_file}. Generating synthetic data...")
        gen_cfg = config.get("data_generation", {})
        df = generate_synthetic_transactions(
            num_samples=gen_cfg.get("num_samples", 30000),
            fraud_ratio=gen_cfg.get("fraud_ratio", 0.025),
            random_seed=gen_cfg.get("random_seed", 42),
            output_path=raw_path,
        )
    else:
        logger.info(f"Loading raw transactions from {raw_file}...")
        df = pd.read_csv(raw_file)

    target_col = config.get("features", {}).get("target", "is_fraud")
    split_cfg = config.get("data_split", {})

    # 2. Stratified train/test split
    logger.info("Splitting dataset into train and test sets...")
    df_train, df_test = train_test_split(
        df,
        test_size=split_cfg.get("test_size", 0.20),
        stratify=df[target_col] if split_cfg.get("stratify", True) else None,
        random_state=split_cfg.get("random_seed", 42),
    )

    # Save processed splits
    df_train.to_csv(paths.get("processed_train_data", "data/processed/train.csv"), index=False)
    df_test.to_csv(paths.get("processed_test_data", "data/processed/test.csv"), index=False)
    logger.info(f"Train set: {len(df_train)} rows | Test set: {len(df_test)} rows")

    # 3. Fit Preprocessor
    preprocessor = FraudPreprocessor(config)
    X_train = preprocessor.fit_transform(df_train)
    y_train = df_train[target_col].values

    X_test = preprocessor.transform(df_test)
    y_test = df_test[target_col].values

    # 4. Model Selection & Cross-Validation
    candidate_cfgs = config.get("models", {}).get("candidates", {})
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_model_name = None
    best_cv_score = -1.0
    cv_results = {}

    logger.info("Evaluating candidate models with 5-fold Stratified Cross-Validation (Metric: PR-AUC)...")
    for name, params in candidate_cfgs.items():
        candidate_model = instantiate_model(name, params)
        scores = cross_val_score(candidate_model, X_train, y_train, cv=cv, scoring="average_precision")
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        cv_results[name] = {"mean_pr_auc": round(mean_score, 4), "std": round(std_score, 4)}
        logger.info(f"  -> Model '{name}': Mean PR-AUC = {mean_score:.4f} (+/- {std_score:.4f})")

        if mean_score > best_cv_score:
            best_cv_score = mean_score
            best_model_name = name

    logger.info(f"Champion Model Selected: '{best_model_name}' (PR-AUC: {best_cv_score:.4f})")

    # 5. Train Champion Model on Full Train Set
    best_params = candidate_cfgs[best_model_name]
    final_model = instantiate_model(best_model_name, best_params)
    final_model.fit(X_train, y_train)

    # 6. Comprehensive Test Set Evaluation & Threshold Tuning
    eval_cfg = config.get("evaluation", {})
    thresh_cfg = config.get("threshold_tuning", {})
    cost_matrix = thresh_cfg.get("cost_matrix", {})
    method = thresh_cfg.get("method", "f1_optimal")

    metrics = evaluate_model(
        model=final_model,
        X_test=X_test,
        y_test=y_test,
        cost_matrix=cost_matrix,
        method=method,
        output_metrics_path=metrics_art_path,
    )

    # 7. Save Artifacts
    # Model
    Path(model_art_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_art_path)
    logger.info(f"Saved champion model artifact to: {model_art_path}")

    # Preprocessor
    preprocessor.save(prep_art_path)

    # Metadata
    metadata = {
        "project": config.get("project", {}),
        "trained_at": datetime.datetime.now().isoformat(),
        "model_name": best_model_name,
        "hyperparameters": best_params,
        "cv_results": cv_results,
        "optimal_threshold": metrics["optimal_threshold"],
        "primary_metric": "pr_auc",
        "test_pr_auc": metrics["pr_auc"],
        "test_roc_auc": metrics["roc_auc"],
        "test_f1": metrics["optimal_threshold_metrics"]["f1"],
        "feature_count": len(preprocessor.feature_names_),
        "risk_tiers": config.get("risk_tiers", {}),
    }

    with open(meta_art_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata artifact to: {meta_art_path}")

    return {
        "model_name": best_model_name,
        "cv_score": best_cv_score,
        "metrics": metrics,
        "metadata": metadata,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fraud Detection ML Pipeline")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    args = parser.parse_args()
    train_pipeline(args.config)
