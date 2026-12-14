import datetime
import json
import os
from pathlib import Path
import sys

# Ensure project root is in sys.path and set as current working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    os.chdir(ROOT_DIR)
except Exception:
    pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data.generate_data import generate_synthetic_transactions
from src.models.predict import FraudPredictor
from src.models.train import train_pipeline

# Configure page settings
st.set_page_config(
    page_title="FraudGuard AI | Enterprise Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design System CSS
st.markdown(
    """
    <style>
    /* Clean typography & layout */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Hero Header */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        border-radius: 14px;
        padding: 1.5rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        backdrop-filter: blur(6px);
        padding: 0.45rem 0.9rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #F8FAFC;
        white-space: nowrap;
    }

    /* Sidebar Brand & Governance Card */
    .brand-box {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.5rem 0 0.75rem 0;
    }
    .brand-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
        margin: 0;
    }
    .brand-caption {
        font-size: 0.78rem;
        color: #64748B;
        margin: 0;
    }
    .gov-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin: 0.5rem 0 1rem 0;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .gov-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.28rem 0;
        font-size: 0.85rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .gov-row:last-child {
        border-bottom: none;
    }
    .gov-label {
        color: #64748B;
        font-weight: 500;
    }
    .gov-val {
        color: #0F172A;
        font-weight: 600;
    }

    /* Metric & Risk Result Cards */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .risk-banner {
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: #FFFFFF;
        font-weight: 600;
        font-size: 1.05rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.75rem 0 1rem 0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    }
    .gauge-wrap {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1rem;
    }
    .gauge-track {
        position: relative;
        height: 12px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: visible;
        margin: 0.5rem 0 0.25rem 0;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
    }
    .gauge-marker {
        position: absolute;
        top: -4px;
        width: 3px;
        height: 20px;
        background: #0F172A;
        border-radius: 2px;
    }
    .driver-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left-width: 4px;
        border-radius: 8px;
        padding: 0.65rem 0.95rem;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
        color: #1E293B;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.6rem 1rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SHIELD_SVG = (
    '<svg width="38" height="38" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 2L4 5.5V11.5C4 16.8 7.4 21.6 12 23C16.6 21.6 20 16.8 20 11.5V5.5L12 2Z" fill="#1E3A8A"/>'
    '<path d="M12 4.2L6 6.8V11.5C6 15.6 8.6 19.4 12 20.7C15.4 19.4 18 15.6 18 11.5V6.8L12 4.2Z" fill="#2563EB"/>'
    '<path d="M9.5 12.2L11.2 13.9L14.8 10.3" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


@st.cache_resource
def load_predictor():
    """Loads inference engine and metadata once; auto-retrains if pickled artifacts are incompatible."""
    model_p = ROOT_DIR / "models_artifacts" / "best_model.joblib"
    prep_p = ROOT_DIR / "models_artifacts" / "preprocessor.joblib"
    meta_p = ROOT_DIR / "models_artifacts" / "metadata.json"

    try:
        return FraudPredictor(
            model_path=str(model_p),
            preprocessor_path=str(prep_p),
            metadata_path=str(meta_p),
        ), None
    except Exception as first_err:
        # Auto-heal if artifacts are missing or incompatible with installed scikit-learn
        try:
            train_pipeline(config_path=str(ROOT_DIR / "config" / "config.yaml"))
            pred = FraudPredictor(
                model_path=str(model_p),
                preprocessor_path=str(prep_p),
                metadata_path=str(meta_p),
            )
            return pred, None
        except Exception as heal_err:
            return None, f"{first_err} (auto-rebuild failed: {heal_err})"


def get_metrics_data():
    """Loads saved metrics JSON if available."""
    p = ROOT_DIR / "models_artifacts" / "metrics.json"
    if p.is_file():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def style_axes(ax):
    """Applies clean minimalist styling to matplotlib axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")


predictor, load_error = load_predictor()
metrics_data = get_metrics_data()

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown(
        f'<div class="brand-box">{SHIELD_SVG}'
        '<div><div class="brand-title">FraudGuard AI</div>'
        '<div class="brand-caption">Enterprise Fraud Defense</div></div></div>',
        unsafe_allow_html=True,
    )

    if predictor:
        meta = predictor.metadata
        model_label = str(meta.get("model_name", "unknown")).replace("_", " ").title()
        pr_auc = meta.get("test_pr_auc", "N/A")
        roc_auc = meta.get("test_roc_auc", "N/A")
        pr_str = f"{pr_auc:.4f}" if isinstance(pr_auc, (int, float)) else str(pr_auc)
        roc_str = f"{roc_auc:.4f}" if isinstance(roc_auc, (int, float)) else str(roc_auc)

        st.markdown(
            f'<div class="gov-card">'
            f'<div class="gov-row"><span class="gov-label">Status</span><span class="gov-val" style="color:#16A34A;">● Online</span></div>'
            f'<div class="gov-row"><span class="gov-label">Champion</span><span class="gov-val">{model_label}</span></div>'
            f'<div class="gov-row"><span class="gov-label">Optimal Threshold</span><span class="gov-val">{predictor.optimal_threshold:.3f}</span></div>'
            f'<div class="gov-row"><span class="gov-label">Test PR-AUC</span><span class="gov-val">{pr_str}</span></div>'
            f'<div class="gov-row"><span class="gov-label">Test ROC-AUC</span><span class="gov-val">{roc_str}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.error(f"Model unavailable: {load_error}")
        if st.button("🔄 Rebuild Model Artifacts", use_container_width=True):
            with st.spinner("Training pipeline running..."):
                train_pipeline(config_path=str(ROOT_DIR / "config" / "config.yaml"))
            st.cache_resource.clear()
            st.rerun()

    st.markdown("##### 🎛️ Decision Threshold")
    default_thresh = float(predictor.optimal_threshold) if predictor else 0.50
    if "threshold_slider" not in st.session_state:
        st.session_state["threshold_slider"] = default_thresh

    threshold_override = st.slider(
        "Fraud Classification Cutoff",
        min_value=0.05,
        max_value=0.95,
        step=0.01,
        key="threshold_slider",
        help="Transactions with fraud probability >= this cutoff are flagged as FRAUD.",
    )

    if predictor and abs(threshold_override - predictor.optimal_threshold) > 1e-4:
        st.caption(f"Custom override active (optimal: {predictor.optimal_threshold:.3f})")
        if st.button("Reset to Optimal Threshold", use_container_width=True):
            st.session_state["threshold_slider"] = float(predictor.optimal_threshold)
            st.rerun()
    else:
        st.caption("Using cost-optimized decision boundary.")

# ----------------- HERO HEADER -----------------
status_pill = (
    f"● Active Model: {str(predictor.metadata.get('model_name', 'Model')).replace('_', ' ').title()} "
    f"| Threshold: {threshold_override:.2f}"
    if predictor
    else "● Model Offline"
)
st.markdown(
    f"""
    <div class="hero-card">
        <div>
            <div class="hero-title">🛡️ FraudGuard Enterprise Intelligence Platform</div>
            <p class="hero-subtitle">Real-time payment fraud prevention, threshold optimization, and explainable risk scoring.</p>
        </div>
        <div class="hero-pill">{status_pill}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Real-Time Inspector",
    "📁 Batch Scanner",
    "📊 Model Analytics & Curves",
    "⚙️ Architecture & API",
])

# ----------------- TAB 1: REAL-TIME INSPECTOR -----------------
PRESETS = {
    "safe": {
        "amount": 42.50, "balance": 3500.0, "type": "PAYMENT", "cat": "grocery",
        "loc": "US", "home": "US", "dist": 3.5, "trust": 0.95, "fails": 0, "age": 820, "channel": "mobile_app",
    },
    "crypto": {
        "amount": 2900.0, "balance": 3100.0, "type": "TRANSFER", "cat": "crypto",
        "loc": "NG", "home": "US", "dist": 9400.0, "trust": 0.12, "fails": 3, "age": 22, "channel": "web",
    },
    "luxury": {
        "amount": 4200.0, "balance": 12000.0, "type": "POS_PURCHASE", "cat": "luxury_goods",
        "loc": "FR", "home": "US", "dist": 6200.0, "trust": 0.45, "fails": 1, "age": 600, "channel": "pos",
    },
    "atm": {
        "amount": 1800.0, "balance": 2000.0, "type": "CASH_OUT", "cat": "utilities",
        "loc": "US", "home": "US", "dist": 180.0, "trust": 0.08, "fails": 4, "age": 45, "channel": "atm",
    },
}

DEFAULT_INPUT = {
    "amount": 125.00, "balance": 2800.00, "type": "PAYMENT", "cat": "grocery",
    "loc": "US", "home": "US", "dist": 8.5, "trust": 0.88, "fails": 0, "age": 450, "channel": "mobile_app",
}

if "inspector_values" not in st.session_state:
    st.session_state["inspector_values"] = DEFAULT_INPUT.copy()

with tab1:
    st.subheader("Transaction Risk Profiler")
    st.caption("Simulate or inspect an individual transaction against the trained ML pipeline and risk policy.")

    col_pre1, col_pre2, col_pre3, col_pre4 = st.columns(4)
    if col_pre1.button("🟢 Safe Grocery Run", use_container_width=True):
        st.session_state["inspector_values"] = PRESETS["safe"].copy()
        st.rerun()
    if col_pre2.button("🔴 Night Crypto Transfer", use_container_width=True):
        st.session_state["inspector_values"] = PRESETS["crypto"].copy()
        st.rerun()
    if col_pre3.button("🟡 High Luxury Spree", use_container_width=True):
        st.session_state["inspector_values"] = PRESETS["luxury"].copy()
        st.rerun()
    if col_pre4.button("🔴 ATM Takeover Cash-out", use_container_width=True):
        st.session_state["inspector_values"] = PRESETS["atm"].copy()
        st.rerun()

    cur = st.session_state["inspector_values"]
    txn_types = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "POS_PURCHASE"]
    merchant_cats = [
        "grocery", "food_dining", "utilities", "entertainment",
        "electronics", "travel", "luxury_goods", "gaming_gambling", "crypto",
    ]
    channels = ["mobile_app", "web", "pos", "atm"]
    home_countries = ["US", "CA", "GB", "DE", "FR", "AU"]
    loc_countries = ["US", "CA", "GB", "DE", "FR", "AU", "NG", "RU", "BR", "SG"]

    with st.form("single_transaction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            with st.container(border=True):
                st.markdown("##### 💳 Financial Details")
                txn_amount = st.number_input(
                    "Transaction Amount ($)",
                    min_value=1.0,
                    max_value=100000.0,
                    value=float(cur["amount"]),
                    step=10.0,
                )
                acct_balance = st.number_input(
                    "Account Balance Before ($)",
                    min_value=0.0,
                    max_value=500000.0,
                    value=float(cur["balance"]),
                    step=100.0,
                )
                txn_type = st.selectbox(
                    "Transaction Type",
                    options=txn_types,
                    index=txn_types.index(cur["type"]),
                )
                merchant_cat = st.selectbox(
                    "Merchant Category",
                    options=merchant_cats,
                    index=merchant_cats.index(cur["cat"]),
                )

        with col2:
            with st.container(border=True):
                st.markdown("##### 📍 Geographic & Channel")
                channel = st.selectbox(
                    "Channel",
                    options=channels,
                    index=channels.index(cur["channel"]),
                )
                customer_home = st.selectbox(
                    "Customer Home Country",
                    options=home_countries,
                    index=home_countries.index(cur["home"]) if cur["home"] in home_countries else 0,
                )
                loc_country = st.selectbox(
                    "Transaction Location Country",
                    options=loc_countries,
                    index=loc_countries.index(cur["loc"]) if cur["loc"] in loc_countries else 0,
                )
                distance_km = st.number_input(
                    "Distance From Home (km)",
                    min_value=0.0,
                    max_value=25000.0,
                    value=float(cur["dist"]),
                    step=5.0,
                )

        with col3:
            with st.container(border=True):
                st.markdown("##### 🔐 Device & Authentication")
                device_trust = st.slider(
                    "Device Trust Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cur["trust"]),
                    step=0.01,
                    help="1.0 = Verified trusted device; 0.0 = Unrecognized or flagged device.",
                )
                failed_attempts = st.slider(
                    "Failed Auth Attempts (Last 24h)",
                    min_value=0,
                    max_value=6,
                    value=int(cur["fails"]),
                )
                account_age = st.number_input(
                    "Account Age (Days)",
                    min_value=1,
                    max_value=4000,
                    value=int(cur["age"]),
                    step=30,
                )

        submit_btn = st.form_submit_button("🔍 Run Fraud Risk Analysis", type="primary", use_container_width=True)

    if submit_btn:
        if predictor is None:
            st.error("Model is not initialized. Please click 'Rebuild Model Artifacts' in the sidebar.")
        else:
            sample_txn = {
                "transaction_id": f"TXN_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}",
                "amount": txn_amount,
                "account_balance_before": acct_balance,
                "transaction_type": txn_type,
                "merchant_category": merchant_cat,
                "channel": channel,
                "customer_home_country": customer_home,
                "location_country": loc_country,
                "distance_from_home": distance_km,
                "device_trust_score": device_trust,
                "failed_attempts_last_24h": failed_attempts,
                "account_age_days": account_age,
                "hour_of_day": datetime.datetime.now().hour,
                "day_of_week": datetime.datetime.now().weekday(),
            }

            result = predictor.predict_single(sample_txn, custom_threshold=threshold_override)

            st.divider()
            st.markdown("### 📋 Risk Assessment Result")

            prob = result["fraud_probability"]
            score = result["risk_score"]
            tier = result["risk_tier"]
            action = result["recommended_action"]
            color = result["tier_color"]
            is_fraud = result["is_fraud"]

            res_col1, res_col2, res_col3, res_col4 = st.columns(4)
            res_col1.metric("Risk Score", f"{score} / 100")
            res_col2.metric("Fraud Probability", f"{prob * 100:.1f}%")
            res_col3.metric("Active Threshold", f"{threshold_override:.3f}")
            res_col4.metric("Decision", "🚨 FRAUD" if is_fraud else "✅ LEGIT")

            # Visual Probability Gauge + Policy Banner
            pct_fill = min(100.0, max(0.0, prob * 100.0))
            thresh_pct = min(100.0, max(0.0, threshold_override * 100.0))
            st.markdown(
                f"""
                <div class="gauge-wrap">
                    <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#475569; font-weight:600;">
                        <span>Probability Meter ({prob*100:.1f}%)</span>
                        <span>Cutoff Marker ({threshold_override*100:.1f}%)</span>
                    </div>
                    <div class="gauge-track">
                        <div class="gauge-fill" style="width:{pct_fill:.1f}%; background:{color};"></div>
                        <div class="gauge-marker" style="left:calc({thresh_pct:.1f}% - 1.5px);"></div>
                    </div>
                </div>
                <div class="risk-banner" style="background-color:{color};">
                    <span>Risk Tier: {tier}</span>
                    <span>Recommended Action: {action}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Explainable Risk Drivers
            st.markdown("#### 🧠 Explainable Risk Drivers")
            border_color = "#DC2626" if (is_fraud or prob > 0.30) else "#16A34A"
            icon = "⚠️" if (is_fraud or prob > 0.30) else "✓"
            for factor in result["risk_factors"]:
                st.markdown(
                    f'<div class="driver-card" style="border-left-color:{border_color};">{icon} {factor}</div>',
                    unsafe_allow_html=True,
                )

# ----------------- TAB 2: BATCH SCANNER -----------------
with tab2:
    st.subheader("Batch Transaction Scanner")
    st.caption("Upload a CSV file or load a sample batch to score hundreds of transactions at once.")

    col_b1, col_b2 = st.columns([2, 1])

    with col_b1:
        uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])

    with col_b2:
        with st.container(border=True):
            st.markdown("**Quick Sample Data**")
            sample_csv_path = ROOT_DIR / "sample_transactions_for_upload.csv"
            if sample_csv_path.is_file() and st.button("📄 Load Repo Sample (50 Txns)", use_container_width=True):
                st.session_state["batch_data"] = pd.read_csv(sample_csv_path)
                st.session_state.pop("evaluated_batch", None)
            if st.button("🎲 Generate 100 Synthetic Txns", use_container_width=True):
                batch_df = generate_synthetic_transactions(
                    num_samples=100,
                    fraud_ratio=0.05,
                    random_seed=int(np.random.randint(1, 9999)),
                )
                st.session_state["batch_data"] = batch_df
                st.session_state.pop("evaluated_batch", None)

    active_batch_df = None
    if uploaded_file is not None:
        try:
            active_batch_df = pd.read_csv(uploaded_file)
            st.session_state["batch_data"] = active_batch_df
        except Exception as e:
            st.error(f"Error loading CSV: {e}")
    elif "batch_data" in st.session_state:
        active_batch_df = st.session_state["batch_data"]

    if active_batch_df is not None and predictor is not None:
        st.info(f"Ready to scan **{len(active_batch_df):,}** transactions.")

        if st.button("🚀 Evaluate Batch for Fraud", type="primary"):
            with st.spinner("Scoring batch transactions..."):
                results = predictor.predict_batch(active_batch_df, custom_threshold=threshold_override)
                res_df = pd.DataFrame(results)

                out_df = active_batch_df.copy()
                out_df["fraud_probability"] = res_df["fraud_probability"]
                out_df["risk_score"] = res_df["risk_score"]
                out_df["risk_tier"] = res_df["risk_tier"]
                out_df["recommended_action"] = res_df["recommended_action"]
                out_df["predicted_fraud"] = res_df["is_fraud"]

                st.session_state["evaluated_batch"] = out_df

    if "evaluated_batch" in st.session_state:
        eval_df = st.session_state["evaluated_batch"]

        st.divider()
        b_kpi1, b_kpi2, b_kpi3, b_kpi4 = st.columns(4)
        total_n = len(eval_df)
        flagged_n = int(eval_df["predicted_fraud"].sum())
        flagged_pct = (flagged_n / total_n) * 100 if total_n else 0.0
        avg_score = eval_df["risk_score"].mean()

        b_kpi1.metric("Total Transactions", f"{total_n:,}")
        b_kpi2.metric("Flagged Fraud", f"{flagged_n:,}")
        b_kpi3.metric("Flagged Ratio", f"{flagged_pct:.1f}%")
        b_kpi4.metric("Avg Risk Score", f"{avg_score:.1f} / 100")

        tier_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        tier_colors = ["#16A34A", "#F59E0B", "#EA580C", "#DC2626"]
        tier_counts = eval_df["risk_tier"].value_counts().reindex(tier_order, fill_value=0)

        c1, c2 = st.columns([1, 1.4])
        with c1:
            with st.container(border=True):
                st.markdown("##### Risk Tier Distribution")
                fig, ax = plt.subplots(figsize=(5, 3.3))
                bars = ax.bar(tier_order, tier_counts.values, color=tier_colors, width=0.55)
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + max(tier_counts.values.max() * 0.02, 0.2),
                        f"{int(h)}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                        color="#1E293B",
                    )
                ax.set_ylabel("Transactions")
                style_axes(ax)
                ax.grid(axis="x", visible=False)
                st.pyplot(fig)

        with c2:
            with st.container(border=True):
                st.markdown("##### Scored Transactions")
                filter_tier = st.multiselect(
                    "Filter by Risk Tier",
                    tier_order,
                    default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                )
                display_df = eval_df[eval_df["risk_tier"].isin(filter_tier)]
                cols_to_show = [
                    c for c in [
                        "transaction_id", "amount", "merchant_category",
                        "risk_score", "fraud_probability", "risk_tier", "recommended_action",
                    ]
                    if c in display_df.columns
                ]
                st.dataframe(display_df[cols_to_show].head(100), use_container_width=True, height=280)

        csv_data = eval_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Scored Fraud Report (CSV)",
            data=csv_data,
            file_name=f"fraud_scored_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

# ----------------- TAB 3: MODEL ANALYTICS & CURVES -----------------
with tab3:
    st.subheader("Model Evaluation & Precision-Recall Dynamics")
    st.caption("Holdout test-set diagnostics, curve analysis, and net financial impact.")

    if metrics_data:
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Precision-Recall AUC", f"{metrics_data.get('pr_auc', 0.0):.4f}")
        m_col2.metric("ROC AUC", f"{metrics_data.get('roc_auc', 0.0):.4f}")
        m_col3.metric("Holdout Optimal F1", f"{metrics_data['optimal_threshold_metrics']['f1']:.4f}")
        m_col4.metric(
            "Net Financial Savings",
            f"${metrics_data['optimal_threshold_metrics']['net_financial_savings']:,.2f}",
        )

        st.divider()
        fig_col1, fig_col2 = st.columns(2)

        with fig_col1:
            with st.container(border=True):
                st.markdown("##### Precision-Recall Curve")
                pr_info = metrics_data.get("pr_curve", {})
                if pr_info.get("recall") and pr_info.get("precision"):
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(
                        pr_info["recall"],
                        pr_info["precision"],
                        color="#2563EB",
                        lw=2.2,
                        label=f"PR AUC = {metrics_data['pr_auc']:.4f}",
                    )
                    ax.set_xlabel("Recall (Detection Rate)")
                    ax.set_ylabel("Precision (PPV)")
                    style_axes(ax)
                    ax.legend(loc="lower left", frameon=True)
                    st.pyplot(fig)

        with fig_col2:
            with st.container(border=True):
                st.markdown("##### ROC Curve")
                roc_info = metrics_data.get("roc_curve", {})
                if roc_info.get("fpr") and roc_info.get("tpr"):
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(
                        roc_info["fpr"],
                        roc_info["tpr"],
                        color="#10B981",
                        lw=2.2,
                        label=f"ROC AUC = {metrics_data['roc_auc']:.4f}",
                    )
                    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", lw=1.2)
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    style_axes(ax)
                    ax.legend(loc="lower right", frameon=True)
                    st.pyplot(fig)

        st.markdown("##### Confusion Matrix (At Optimal Threshold)")
        cm_data = metrics_data["optimal_threshold_metrics"]["confusion_matrix"]
        cm_matrix = np.array([
            [cm_data["tn"], cm_data["fp"]],
            [cm_data["fn"], cm_data["tp"]],
        ])

        cm_col, _ = st.columns([1.1, 1])
        with cm_col:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(5, 3.4))
                sns.heatmap(
                    cm_matrix,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    ax=ax,
                    xticklabels=["Predicted Legit", "Predicted Fraud"],
                    yticklabels=["Actual Legit", "Actual Fraud"],
                )
                ax.set_title(f"Optimal Threshold = {metrics_data['optimal_threshold']:.3f}", fontsize=10)
                st.pyplot(fig)
    else:
        st.info("Metrics data not found. Run the training pipeline to populate performance curves.")

# ----------------- TAB 4: ARCHITECTURE & API -----------------
with tab4:
    active_model_name = (
        str(predictor.metadata.get("model_name", "RandomForest / HistGradientBoosting")).replace("_", " ").title()
        if predictor
        else "Champion Classifier"
    )
    st.subheader("System Architecture & REST API Guide")
    st.markdown(
        f"""
        ### 🏛️ Microservice Architecture
        - **Inference Pipeline**: Feature Engineering → Scikit-Learn `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) → **{active_model_name}** → Threshold & Risk-Tier Engine.
        - **FastAPI Backend**: Real-time `/predict` and high-throughput `/batch-predict` endpoints with Swagger UI at `/docs`.
        - **Streamlit Console**: Interactive single-transaction profiler, batch CSV scanner, and model governance analytics.
        - **Single-Command Runner**: `python start.py` sets up `.venv`, verifies artifacts, and launches both services.

        ### 🔌 API Endpoints
        | Method | Endpoint | Description |
        |---|---|---|
        | `GET` | `/health` | Service health status and active threshold check |
        | `GET` | `/model-info` | Active model architecture, hyperparameters, and PR-AUC |
        | `POST` | `/predict` | Real-time single transaction scoring |
        | `POST` | `/batch-predict` | High-volume batch transaction evaluation |

        ### 💻 Sample cURL Request
        ```bash
        curl -X POST "http://localhost:8000/predict" \\
          -H "Content-Type: application/json" \\
          -d '{{
            "transaction": {{
              "transaction_id": "TXN_TEST_101",
              "amount": 1850.0,
              "transaction_type": "TRANSFER",
              "merchant_category": "crypto",
              "channel": "web",
              "location_country": "NG",
              "customer_home_country": "US",
              "distance_from_home": 8500.0,
              "device_trust_score": 0.15,
              "failed_attempts_last_24h": 3,
              "account_balance_before": 2100.0,
              "account_age_days": 25
            }}
          }}'
        ```
        """
    )
