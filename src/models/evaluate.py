import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.logger import setup_logger

logger = setup_logger("Evaluator")


def calculate_cost_savings(
    tp: int,
    fp: int,
    fn: int,
    cost_matrix: Dict[str, float],
) -> float:
    """
    Computes dollar business impact based on prevented fraud, missed fraud, and friction cost.
    """
    avg_loss = cost_matrix.get("avg_fraud_loss", 450.0)
    inv_cost = cost_matrix.get("investigation_cost", 15.0)
    recovery_rate = cost_matrix.get("fraud_recovery_rate", 0.90)

    fraud_prevented_value = tp * (avg_loss * recovery_rate)
    fraud_lost_value = fn * avg_loss
    investigation_expenses = fp * inv_cost

    net_value = fraud_prevented_value - fraud_lost_value - investigation_expenses
    return float(net_value)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    cost_matrix: Optional[Dict[str, float]] = None,
    method: str = "f1_optimal",
) -> Tuple[float, Dict[str, Any]]:
    """
    Searches thresholds in [0.05, 0.95] to find the optimal decision boundary.
    Can optimize for maximum F1-score or maximum Net Financial Savings.
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    best_thresh = 0.50
    best_f1 = -1.0
    best_savings = -float("inf")
    metrics_at_best: Dict[str, Any] = {}

    cm_config = cost_matrix or {"avg_fraud_loss": 450.0, "investigation_cost": 15.0, "fraud_recovery_rate": 0.90}

    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

        cur_f1 = f1_score(y_true, preds, zero_division=0)
        cur_prec = precision_score(y_true, preds, zero_division=0)
        cur_rec = recall_score(y_true, preds, zero_division=0)
        cur_savings = calculate_cost_savings(int(tp), int(fp), int(fn), cm_config)

        if method == "f1_optimal":
            if cur_f1 > best_f1:
                best_f1 = cur_f1
                best_thresh = float(t)
                metrics_at_best = {
                    "threshold": float(t),
                    "f1": float(cur_f1),
                    "precision": float(cur_prec),
                    "recall": float(cur_rec),
                    "financial_savings": float(cur_savings),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }
        else: # cost_sensitive
            if cur_savings > best_savings:
                best_savings = cur_savings
                best_thresh = float(t)
                metrics_at_best = {
                    "threshold": float(t),
                    "f1": float(cur_f1),
                    "precision": float(cur_prec),
                    "recall": float(cur_rec),
                    "financial_savings": float(cur_savings),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }

    logger.info(f"Optimal decision threshold found: {best_thresh:.3f} ({method}) | F1: {metrics_at_best.get('f1', 0.0):.4f} | Recall: {metrics_at_best.get('recall', 0.0):.4f}")
    return best_thresh, metrics_at_best


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cost_matrix: Optional[Dict[str, float]] = None,
    method: str = "f1_optimal",
    output_metrics_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Full comprehensive evaluation suite for the fraud classification model.
    """
    y_probs = model.predict_proba(X_test)[:, 1]

    # Overall probabilistic metrics
    roc_auc = float(roc_auc_score(y_test, y_probs))
    pr_auc = float(average_precision_score(y_test, y_probs))
    brier = float(brier_score_loss(y_test, y_probs))

    # Optimal threshold search
    opt_threshold, thresh_details = find_optimal_threshold(
        y_test, y_probs, cost_matrix=cost_matrix, method=method
    )

    # Predictions at standard 0.50 threshold vs optimal threshold
    std_preds = (y_probs >= 0.50).astype(int)
    opt_preds = (y_probs >= opt_threshold).astype(int)

    std_tn, std_fp, std_fn, std_tp = confusion_matrix(y_test, std_preds, labels=[0, 1]).ravel()
    opt_tn, opt_fp, opt_fn, opt_tp = confusion_matrix(y_test, opt_preds, labels=[0, 1]).ravel()

    # ROC curve points (subsampled for lightweight JSON dashboard rendering)
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    precision_pts, recall_pts, _ = precision_recall_curve(y_test, y_probs)

    step = max(1, len(fpr) // 100)
    step_pr = max(1, len(precision_pts) // 100)

    cm_cfg = cost_matrix or {"avg_fraud_loss": 450.0, "investigation_cost": 15.0, "fraud_recovery_rate": 0.90}

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "optimal_threshold": round(opt_threshold, 4),
        "test_sample_count": int(len(y_test)),
        "actual_fraud_count": int(np.sum(y_test)),
        "actual_legit_count": int(len(y_test) - np.sum(y_test)),
        "standard_threshold_0_5": {
            "precision": round(float(precision_score(y_test, std_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, std_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, std_preds, zero_division=0)), 4),
            "confusion_matrix": {
                "tn": int(std_tn),
                "fp": int(std_fp),
                "fn": int(std_fn),
                "tp": int(std_tp),
            },
            "net_financial_savings": round(calculate_cost_savings(std_tp, std_fp, std_fn, cm_cfg), 2),
        },
        "optimal_threshold_metrics": {
            "threshold": round(opt_threshold, 4),
            "precision": round(float(precision_score(y_test, opt_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, opt_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, opt_preds, zero_division=0)), 4),
            "confusion_matrix": {
                "tn": int(opt_tn),
                "fp": int(opt_fp),
                "fn": int(opt_fn),
                "tp": int(opt_tp),
            },
            "net_financial_savings": round(calculate_cost_savings(opt_tp, opt_fp, opt_fn, cm_cfg), 2),
        },
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[::step]],
            "tpr": [round(float(x), 4) for x in tpr[::step]],
        },
        "pr_curve": {
            "recall": [round(float(x), 4) for x in recall_pts[::step_pr]],
            "precision": [round(float(x), 4) for x in precision_pts[::step_pr]],
        },
    }

    logger.info(f"Test Set PR-AUC: {metrics['pr_auc']} | ROC-AUC: {metrics['roc_auc']}")
    logger.info(f"Optimal Threshold ({opt_threshold:.3f}) -> F1: {metrics['optimal_threshold_metrics']['f1']} | Recall: {metrics['optimal_threshold_metrics']['recall']} | Precision: {metrics['optimal_threshold_metrics']['precision']}")

    if output_metrics_path:
        out_p = Path(output_metrics_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved evaluation metrics to: {out_p.resolve()}")

    return metrics
