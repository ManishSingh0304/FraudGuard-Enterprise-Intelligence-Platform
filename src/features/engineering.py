from typing import Any, Dict, List
import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes derived temporal, behavioral, geographic, and risk interaction features.
    Accepts raw DataFrame and returns DataFrame with engineered features appended.
    """
    df = df.copy()

    # Temporal features
    if "timestamp" in df.columns:
        dt_series = pd.to_datetime(df["timestamp"])
        df["hour_of_day"] = dt_series.dt.hour
        df["day_of_week"] = dt_series.dt.dayofweek
    else:
        # Fallbacks if timestamp is absent in real-time request
        if "hour_of_day" not in df.columns:
            df["hour_of_day"] = 12
        if "day_of_week" not in df.columns:
            df["day_of_week"] = 2

    df["is_weekend"] = df["day_of_week"].apply(lambda d: 1 if d >= 5 else 0)
    df["is_night_time"] = df["hour_of_day"].apply(lambda h: 1 if h in [23, 0, 1, 2, 3, 4, 5] else 0)

    # Geographic anomaly
    loc_c = df["location_country"].astype(str) if "location_country" in df.columns else ""
    home_c = df["customer_home_country"].astype(str) if "customer_home_country" in df.columns else ""
    df["is_foreign_transaction"] = (loc_c != home_c).astype(int)

    # Behavioral ratios (safe division)
    bal = pd.to_numeric(df.get("account_balance_before", 100.0), errors="coerce").fillna(100.0)
    amt = pd.to_numeric(df.get("amount", 0.0), errors="coerce").fillna(0.0)
    age = pd.to_numeric(df.get("account_age_days", 365.0), errors="coerce").fillna(365.0)
    fails = pd.to_numeric(df.get("failed_attempts_last_24h", 0), errors="coerce").fillna(0)
    d_trust = pd.to_numeric(df.get("device_trust_score", 0.8), errors="coerce").fillna(0.8)

    df["balance_impact_ratio"] = amt / (bal + 1.0)
    df["amount_to_age_ratio"] = amt / (age + 1.0)

    # Risk velocity interaction
    df["risk_velocity_score"] = (fails * 1.5) + ((1.0 - d_trust.clip(0.0, 1.0)) * 2.0)

    # Merchant risk category
    high_risk_cats = {"crypto", "gaming_gambling", "luxury_goods"}
    if "merchant_category" in df.columns:
        df["high_risk_merchant"] = df["merchant_category"].astype(str).str.lower().apply(
            lambda c: 1 if c in high_risk_cats else 0
        )
    else:
        df["high_risk_merchant"] = 0

    return df


def extract_risk_reasons(row: Dict[str, Any], prob: float) -> List[str]:
    """
    Generates human-readable explanations and risk triggers for why a transaction
    was flagged or received a particular risk score.
    """
    reasons = []

    amt = float(row.get("amount", 0.0))
    bal = float(row.get("account_balance_before", 1000.0))
    dist = float(row.get("distance_from_home", 0.0))
    d_trust = float(row.get("device_trust_score", 0.8))
    fails = int(row.get("failed_attempts_last_24h", 0))
    category = str(row.get("merchant_category", "")).lower()
    loc = str(row.get("location_country", "")).upper()
    home = str(row.get("customer_home_country", "")).upper()
    ttype = str(row.get("transaction_type", "")).upper()

    hour = int(row.get("hour_of_day", 12))

    if bal > 0 and (amt / bal) > 0.65:
        reasons.append(f"High balance impact: Transaction (${amt:,.2f}) depletes {amt/bal*100:.1f}% of current balance.")

    if loc != home and loc != "":
        reasons.append(f"Geographic mismatch: Transaction originated from {loc}, customer home is {home}.")

    if dist > 1000.0:
        reasons.append(f"Significant distance from home: {dist:,.1f} km away from registered residence.")

    if d_trust < 0.35:
        reasons.append(f"Unrecognized/low-trust device: Trust score is {d_trust:.2f} (high fraud correlation).")

    if fails >= 2:
        reasons.append(f"Multiple authentication failures: {fails} failed attempts detected in the last 24 hours.")

    if category in ["crypto", "gaming_gambling", "luxury_goods"]:
        reasons.append(f"High-risk merchant industry: '{category}' category has elevated chargeback and fraud rate.")

    if ttype in ["CASH_OUT", "TRANSFER"] and amt > 1500.0:
        reasons.append(f"Large liquid outflow: {ttype} of ${amt:,.2f} carries elevated transfer risk.")

    if hour in [1, 2, 3, 4, 5]:
        reasons.append(f"Off-hours activity: Transaction executed at {hour:02d}:00 local time.")

    if not reasons and prob > 0.40:
        reasons.append("Complex non-linear behavioral anomaly detected across multi-feature interaction.")
    elif not reasons:
        reasons.append("Normal transaction behavior: All attributes align with baseline profile.")

    return reasons
