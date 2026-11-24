import argparse
import datetime
import os
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from src.utils.logger import load_config, setup_logger

logger = setup_logger("DataGenerator")


def generate_synthetic_transactions(
    num_samples: int = 30000,
    fraud_ratio: float = 0.025,
    random_seed: int = 42,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generates a realistic synthetic banking/payments transaction dataset
    with realistic distributions and fraud patterns.
    """
    np.random.seed(random_seed)
    logger.info(f"Generating {num_samples} transactions with target fraud ratio {fraud_ratio*100:.2f}%...")

    num_fraud = int(num_samples * fraud_ratio)
    num_legit = num_samples - num_fraud

    # Customer base
    num_customers = max(1000, num_samples // 10)
    customer_ids = [f"CUST_{i:06d}" for i in range(1, num_customers + 1)]
    countries = ["US", "US", "US", "CA", "GB", "DE", "FR", "SG", "AU", "NG", "BR"]
    customer_countries = {cid: np.random.choice(["US", "CA", "GB", "DE", "FR", "AU"], p=[0.65, 0.10, 0.10, 0.05, 0.05, 0.05]) for cid in customer_ids}
    customer_account_age = {cid: int(np.random.gamma(shape=2.5, scale=300)) + 5 for cid in customer_ids}
    customer_typical_balance = {cid: float(np.random.lognormal(mean=7.8, sigma=1.2)) for cid in customer_ids}

    def generate_records(count: int, is_fraud: int) -> pd.DataFrame:
        chosen_cust = np.random.choice(customer_ids, size=count)
        home_country = [customer_countries[c] for c in chosen_cust]
        account_age = [customer_account_age[c] for c in chosen_cust]
        base_balance = [customer_typical_balance[c] for c in chosen_cust]

        # Timestamps over 60 days
        base_time = datetime.datetime.now() - datetime.timedelta(days=60)
        random_seconds = np.random.randint(0, 60 * 86400, size=count)
        timestamps = [base_time + datetime.timedelta(seconds=int(s)) for s in random_seconds]

        # Categories & channels
        legit_categories = ["grocery", "food_dining", "utilities", "entertainment", "electronics", "travel", "luxury_goods", "gaming_gambling", "crypto"]
        legit_cat_p = [0.35, 0.25, 0.15, 0.10, 0.07, 0.04, 0.02, 0.01, 0.01]
        
        fraud_cat_p = [0.03, 0.02, 0.01, 0.04, 0.25, 0.15, 0.20, 0.15, 0.15]

        cat_probs = fraud_cat_p if is_fraud else legit_cat_p
        categories = np.random.choice(legit_categories, size=count, p=cat_probs)

        types_legit = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "POS_PURCHASE"]
        types_legit_p = [0.45, 0.15, 0.05, 0.20, 0.15]
        types_fraud_p = [0.10, 0.40, 0.35, 0.05, 0.10]
        t_probs = types_fraud_p if is_fraud else types_legit_p
        txn_types = np.random.choice(types_legit, size=count, p=t_probs)

        channels = ["mobile_app", "web", "pos", "atm"]
        ch_probs = [0.35, 0.45, 0.10, 0.10] if is_fraud else [0.55, 0.25, 0.15, 0.05]
        channel_vals = np.random.choice(channels, size=count, p=ch_probs)

        # Balances and amounts
        balances = []
        amounts = []
        distances = []
        device_trust = []
        failed_attempts = []
        loc_countries = []

        for i in range(count):
            bal = max(10.0, float(np.random.normal(loc=base_balance[i], scale=base_balance[i] * 0.2)))
            h_country = home_country[i]

            if is_fraud:
                # Fraud characteristics
                # High amount relative to balance or large spike
                fraud_mode = np.random.choice(["takeover", "overseas", "night_drain", "luxury_spree"])
                if fraud_mode == "takeover":
                    amt = float(np.random.uniform(0.65, 0.98) * bal)
                    dist = float(np.random.exponential(scale=350))
                    d_trust = float(np.random.beta(a=1.2, b=6.0)) # heavily skewed towards 0.0 - 0.25
                    fails = int(np.random.choice([1, 2, 3, 4, 5], p=[0.2, 0.35, 0.25, 0.15, 0.05]))
                    loc_c = h_country if np.random.rand() > 0.4 else np.random.choice(["RU", "NG", "BR", "SG", "GB"])
                elif fraud_mode == "overseas":
                    amt = float(np.random.lognormal(mean=6.5, sigma=1.0)) # $500 - $3000
                    dist = float(np.random.uniform(1500, 11000))
                    d_trust = float(np.random.beta(a=2.0, b=4.0))
                    fails = int(np.random.choice([0, 1, 2, 3], p=[0.5, 0.3, 0.15, 0.05]))
                    loc_c = np.random.choice(["RU", "NG", "BR", "SG", "FR", "DE"])
                elif fraud_mode == "night_drain":
                    amt = float(np.random.uniform(0.75, 0.99) * bal)
                    dist = float(np.random.exponential(scale=100))
                    d_trust = float(np.random.uniform(0.05, 0.45))
                    fails = int(np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
                    loc_c = h_country
                else: # luxury_spree
                    amt = float(np.random.uniform(1200, 8500))
                    dist = float(np.random.exponential(scale=500))
                    d_trust = float(np.random.beta(a=1.5, b=4.5))
                    fails = int(np.random.choice([0, 1, 2], p=[0.6, 0.3, 0.1]))
                    loc_c = np.random.choice(countries)
            else:
                # Legitimate transactions
                amt = float(np.random.lognormal(mean=3.5, sigma=1.1)) # typical $10 - $250
                amt = min(amt, bal * 0.70) # rarely spends > 70% in a single normal txn
                dist = float(np.random.exponential(scale=8.0)) # mostly within 10-20km
                # occasional legitimate travel (5%)
                if np.random.rand() < 0.05:
                    dist = float(np.random.uniform(200, 3000))
                    loc_c = np.random.choice(["CA", "GB", "FR", "DE", "AU"])
                else:
                    loc_c = h_country

                d_trust = float(np.random.beta(a=6.0, b=1.5)) # skewed towards 0.75 - 0.99
                fails = int(np.random.choice([0, 1, 2], p=[0.94, 0.05, 0.01]))

            balances.append(round(bal, 2))
            amounts.append(max(1.0, round(amt, 2)))
            distances.append(round(dist, 2))
            device_trust.append(round(min(1.0, max(0.0, d_trust)), 3))
            failed_attempts.append(fails)
            loc_countries.append(loc_c)

        df = pd.DataFrame({
            "customer_id": chosen_cust,
            "timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in timestamps],
            "amount": amounts,
            "transaction_type": txn_types,
            "merchant_category": categories,
            "channel": channel_vals,
            "location_country": loc_countries,
            "customer_home_country": home_country,
            "distance_from_home": distances,
            "device_trust_score": device_trust,
            "failed_attempts_last_24h": failed_attempts,
            "account_balance_before": balances,
            "account_age_days": account_age,
            "is_fraud": [is_fraud] * count,
        })
        return df

    logger.info(f"Synthesizing {num_legit} legitimate transactions...")
    df_legit = generate_records(num_legit, is_fraud=0)

    logger.info(f"Synthesizing {num_fraud} fraudulent transactions...")
    df_fraud = generate_records(num_fraud, is_fraud=1)

    # Combine and shuffle
    df_combined = pd.concat([df_legit, df_fraud], ignore_index=True)
    df_combined = df_combined.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Assign unique IDs
    df_combined.insert(0, "transaction_id", [f"TXN_{i+1:08d}" for i in range(len(df_combined))])

    logger.info(f"Dataset generated. Shape: {df_combined.shape}, Fraud Count: {df_combined['is_fraud'].sum()} ({df_combined['is_fraud'].mean()*100:.2f}%)")

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_combined.to_csv(out_p, index=False)
        logger.info(f"Saved dataset to {out_p.resolve()}")

    return df_combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic transaction fraud data")
    parser.add_argument("--samples", type=int, default=30000, help="Number of samples")
    parser.add_argument("--fraud-ratio", type=float, default=0.025, help="Target fraud ratio")
    parser.add_argument("--output", type=str, default="data/raw/transactions.csv", help="Output path")
    args = parser.parse_args()

    generate_synthetic_transactions(
        num_samples=args.samples,
        fraud_ratio=args.fraud_ratio,
        output_path=args.output,
    )
