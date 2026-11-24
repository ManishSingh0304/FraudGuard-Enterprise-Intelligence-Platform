import datetime
import json
import os
from pathlib import Path
import sys

# Ensure project root is in sys.path and set as current working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
     sys.path.insert(0, str(ROOT_DIR))  # <--- HERE IS THE INJECTION
try:
     os.chdir(ROOT_DIR)
except Exception:
     pass
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st 
# Project ML and data imports
from src.models.predict import FraudPredictor           # <--- HERE IS THE IMPORT

from src.data.generate_data import generate_synthetic_transactions

# Configure page settings
st.set_page_config(
    page_title="FraudGuard AI - Enterprise Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .risk-badge {
        font-weight: 700;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor():
    """Loads inference engine and metadata once."""
    try:
        model_p = ROOT_DIR / "models_artifacts" / "best_model.joblib"
        prep_p = ROOT_DIR / "models_artifacts" / "preprocessor.joblib"
        meta_p = ROOT_DIR / "models_artifacts" / "metadata.json"
        return FraudPredictor(
            model_path=str(model_p),
            preprocessor_path=str(prep_p),
            metadata_path=str(meta_p),
        )
    except Exception as e:
        st.sidebar.error(f"Error loading predictor: {e}")
        return None


def get_metrics_data():
    """Loads saved metrics JSON if available."""
    p = ROOT_DIR / "models_artifacts" / "metrics.json"
    if p.is_file():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


predictor = load_predictor()
metrics_data = get_metrics_data()

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=70)
st.sidebar.title("FraudGuard AI")
st.sidebar.caption("Machine Learning Fraud Defense Engine")

if predictor:
    st.sidebar.success(f"Model Active: {predictor.metadata.get('model_name', 'HistGBM')}")
    st.sidebar.info(f"Optimal Threshold: **{predictor.optimal_threshold:.3f}**")
    st.sidebar.markdown(f"**Test PR-AUC:** {predictor.metadata.get('test_pr_auc', 'N/A')}")
    st.sidebar.markdown(f"**Test ROC-AUC:** {predictor.metadata.get('test_roc_auc', 'N/A')}")
else:
    st.sidebar.warning("⚠️ Model Artifacts not found. Please run the training pipeline.")

st.sidebar.divider()
threshold_override = st.sidebar.slider(
    "Decision Threshold Tuning",
    min_value=0.05,
    max_value=0.95,
    value=float(predictor.optimal_threshold) if predictor else 0.50,
    step=0.01,
    help="Transactions with fraud probability >= this value are classified as FRAUD."
)

# Header
st.markdown('<div class="main-header">🛡️ FraudGuard Enterprise Intelligence Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-time payment fraud prevention, cost-sensitive threshold optimization, and transparent risk explainability.</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Real-Time Inspector",
    "📁 Batch Scanner",
    "📊 Model Analytics & Curves",
    "⚙️ Architecture & API",
])

# ----------------- TAB 1: REAL-TIME INSPECTOR -----------------
with tab1:
    st.subheader("Transaction Risk Profiler")
    st.markdown("Evaluate individual transactions against trained behavioral models and decision thresholds.")

    # Preset Scenarios
    st.markdown("**Load Preset Scenario:**")
    col_pre1, col_pre2, col_pre3, col_pre4 = st.columns(4)

    preset = None
    if col_pre1.button("🟢 Safe Grocery Run"):
        preset = {
            "amount": 42.50, "balance": 3500.0, "type": "PAYMENT", "cat": "grocery",
            "loc": "US", "home": "US", "dist": 3.5, "trust": 0.95, "fails": 0, "age": 820, "channel": "mobile_app"
        }
    if col_pre2.button("🔴 Night Crypto Transfer"):
        preset = {
            "amount": 2900.0, "balance": 3100.0, "type": "TRANSFER", "cat": "crypto",
            "loc": "NG", "home": "US", "dist": 9400.0, "trust": 0.12, "fails": 3, "age": 22, "channel": "web"
        }
    if col_pre3.button("🟡 High Luxury Spree"):
        preset = {
            "amount": 4200.0, "balance": 12000.0, "type": "POS_PURCHASE", "cat": "luxury_goods",
            "loc": "FR", "home": "US", "dist": 6200.0, "trust": 0.45, "fails": 1, "age": 600, "channel": "pos"
        }
    if col_pre4.button("🔴 ATM Takeover Cash-out"):
        preset = {
            "amount": 1800.0, "balance": 2000.0, "type": "CASH_OUT", "cat": "utilities",
            "loc": "US", "home": "US", "dist": 180.0, "trust": 0.08, "fails": 4, "age": 45, "channel": "atm"
        }

    with st.form("single_transaction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 💳 Financial Details")
            txn_amount = st.number_input(
                "Transaction Amount ($)",
                min_value=1.0,
                max_value=100000.0,
                value=float(preset["amount"]) if preset else 125.00,
                step=10.0,
            )
            acct_balance = st.number_input(
                "Account Balance Before ($)",
                min_value=0.0,
                max_value=500000.0,
                value=float(preset["balance"]) if preset else 2800.00,
                step=100.0,
            )
            txn_type = st.selectbox(
                "Transaction Type",
                options=["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "POS_PURCHASE"],
                index=["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "POS_PURCHASE"].index(preset["type"]) if preset else 0,
            )
            merchant_cat = st.selectbox(
                "Merchant Category",
                options=["grocery", "food_dining", "utilities", "entertainment", "electronics", "travel", "luxury_goods", "gaming_gambling", "crypto"],
                index=["grocery", "food_dining", "utilities", "entertainment", "electronics", "travel", "luxury_goods", "gaming_gambling", "crypto"].index(preset["cat"]) if preset else 0,
            )

        with col2:
            st.markdown("##### 📍 Geographic & Channel")
            channel = st.selectbox(
                "Channel",
                options=["mobile_app", "web", "pos", "atm"],
                index=["mobile_app", "web", "pos", "atm"].index(preset["channel"]) if preset else 0,
            )
            customer_home = st.selectbox(
                "Customer Home Country",
                options=["US", "CA", "GB", "DE", "FR", "AU"],
                index=["US", "CA", "GB", "DE", "FR", "AU"].index(preset["home"]) if preset and preset["home"] in ["US", "CA", "GB", "DE", "FR", "AU"] else 0,
            )
            loc_country = st.selectbox(
                "Transaction Location Country",
                options=["US", "CA", "GB", "DE", "FR", "AU", "NG", "RU", "BR", "SG"],
                index=["US", "CA", "GB", "DE", "FR", "AU", "NG", "RU", "BR", "SG"].index(preset["loc"]) if preset and preset["loc"] in ["US", "CA", "GB", "DE", "FR", "AU", "NG", "RU", "BR", "SG"] else 0,
            )
            distance_km = st.number_input(
                "Distance From Home (km)",
                min_value=0.0,
                max_value=25000.0,
                value=float(preset["dist"]) if preset else 8.5,
                step=5.0,
            )

        with col3:
            st.markdown("##### 🔐 Device & Authentication")
            device_trust = st.slider(
                "Device Trust Score",
                min_value=0.0,
                max_value=1.0,
                value=float(preset["trust"]) if preset else 0.88,
                step=0.01,
                help="1.0 = Known, verified device with established history; 0.0 = New, unknown or flagged device.",
            )
            failed_attempts = st.slider(
                "Failed Auth Attempts (Last 24h)",
                min_value=0,
                max_value=6,
                value=int(preset["fails"]) if preset else 0,
            )
            account_age = st.number_input(
                "Account Age (Days)",
                min_value=1,
                max_value=4000,
                value=int(preset["age"]) if preset else 450,
                step=30,
            )

        submit_btn = st.form_submit_button("🔍 Run Fraud Risk Analysis", use_container_width=True)

    if submit_btn:
        if predictor is None:
            st.error("Model is not initialized. Please ensure the model is trained first.")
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

            res_col1, res_col2, res_col3, res_col4 = st.columns(4)

            prob = result["fraud_probability"]
            score = result["risk_score"]
            tier = result["risk_tier"]
            action = result["recommended_action"]
            color = result["tier_color"]
            is_fraud = result["is_fraud"]

            res_col1.metric("Risk Score (0-100)", f"{score}/100")
            res_col2.metric("Fraud Probability", f"{prob*100:.1f}%")
            res_col3.metric("Decision Threshold", f"{threshold_override:.3f}")
            res_col4.metric("Flagged Status", "🚨 FRAUD" if is_fraud else "✅ LEGIT")

            # Risk Tier Banner
            st.markdown(
                f"""
                <div style="background-color: {color}; color: white; padding: 12px 20px; border-radius: 8px; font-size: 1.15rem; font-weight: bold; margin-bottom: 15px;">
                    Risk Tier: {tier} &nbsp;|&nbsp; Recommended Policy Action: {action}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Risk factors
            st.markdown("#### 🧠 Explainable Risk Drivers")
            for factor in result["risk_factors"]:
                if is_fraud or prob > 0.30:
                    st.warning(f"⚠️ {factor}")
                else:
                    st.success(f"✓ {factor}")

# ----------------- TAB 2: BATCH SCANNER -----------------
with tab2:
    st.subheader("Batch Transaction Scanner")
    st.markdown("Upload a CSV file containing transactions or generate an on-the-fly sample batch.")

    col_b1, col_b2 = st.columns([2, 1])

    with col_b1:
        uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])

    with col_b2:
        st.markdown("**Or generate live sample batch:**")
        if st.button("Generate 100 Sample Transactions"):
            batch_df = generate_synthetic_transactions(num_samples=100, fraud_ratio=0.05, random_seed=np.random.randint(1, 9999))
            st.session_state["batch_data"] = batch_df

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
        st.write(f"Loaded batch: **{len(active_batch_df)}** transactions.")

        if st.button("🚀 Evaluate Batch for Fraud"):
            with st.spinner("Analyzing batch transactions..."):
                results = predictor.predict_batch(active_batch_df, custom_threshold=threshold_override)
                res_df = pd.DataFrame(results)

                # Merge predictions with original data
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
        flagged_pct = (flagged_n / total_n) * 100
        avg_score = eval_df["risk_score"].mean()

        b_kpi1.metric("Total Transactions", f"{total_n:,}")
        b_kpi2.metric("Flagged Fraud", f"{flagged_n:,}")
        b_kpi3.metric("Flagged Ratio", f"{flagged_pct:.1f}%")
        b_kpi4.metric("Avg Risk Score", f"{avg_score:.1f}/100")

        # Breakdown chart
        tier_counts = eval_df["risk_tier"].value_counts().reindex(["LOW", "MEDIUM", "HIGH", "CRITICAL"], fill_value=0)
        
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("##### Risk Tier Breakdown")
            st.bar_chart(tier_counts)

        with c2:
            st.markdown("##### Filtered Records")
            filter_tier = st.multiselect("Filter by Tier", ["LOW", "MEDIUM", "HIGH", "CRITICAL"], default=["HIGH", "CRITICAL", "MEDIUM", "LOW"])
            display_df = eval_df[eval_df["risk_tier"].isin(filter_tier)]
            st.dataframe(display_df[["transaction_id", "amount", "merchant_category", "risk_score", "fraud_probability", "risk_tier", "recommended_action"]].head(50))

        # Download CSV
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
    st.markdown("Examine diagnostic performance metrics, ROC curve, and PR curve on holdout test data.")

    if metrics_data:
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Precision-Recall AUC", f"{metrics_data.get('pr_auc', 0.0):.4f}")
        m_col2.metric("ROC AUC", f"{metrics_data.get('roc_auc', 0.0):.4f}")
        m_col3.metric("Holdout Optimal F1", f"{metrics_data['optimal_threshold_metrics']['f1']:.4f}")
        m_col4.metric("Net Financial Savings", f"${metrics_data['optimal_threshold_metrics']['net_financial_savings']:,.2f}")

        st.divider()

        fig_col1, fig_col2 = st.columns(2)

        # PR Curve
        with fig_col1:
            st.markdown("##### Precision-Recall Curve (Crucial for Imbalance)")
            pr_info = metrics_data.get("pr_curve", {})
            if pr_info.get("recall") and pr_info.get("precision"):
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(pr_info["recall"], pr_info["precision"], color="#2563EB", lw=2, label=f"PR curve (AUC = {metrics_data['pr_auc']:.3f})")
                ax.set_xlabel("Recall (Detection Rate)")
                ax.set_ylabel("Precision (Positive Predictive Value)")
                ax.set_title("Precision-Recall Curve")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend(loc="lower left")
                st.pyplot(fig)

        # ROC Curve
        with fig_col2:
            st.markdown("##### Receiver Operating Characteristic (ROC) Curve")
            roc_info = metrics_data.get("roc_curve", {})
            if roc_info.get("fpr") and roc_info.get("tpr"):
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(roc_info["fpr"], roc_info["tpr"], color="#10B981", lw=2, label=f"ROC curve (AUC = {metrics_data['roc_auc']:.3f})")
                ax.plot([0, 1], [0, 1], color="grey", linestyle="--")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend(loc="lower right")
                st.pyplot(fig)

        # Confusion Matrix
        st.divider()
        st.markdown("##### Confusion Matrix (At Optimal Decision Threshold)")
        cm_data = metrics_data["optimal_threshold_metrics"]["confusion_matrix"]
        cm_matrix = np.array([
            [cm_data["tn"], cm_data["fp"]],
            [cm_data["fn"], cm_data["tp"]],
        ])

        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.heatmap(cm_matrix, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Predicted Legit", "Predicted Fraud"],
                    yticklabels=["Actual Legit", "Actual Fraud"])
        ax.set_title(f"Optimal Threshold = {metrics_data['optimal_threshold']:.3f}")
        st.pyplot(fig)
    else:
        st.info("Metrics data not found. Please train the model to populate performance curves.")

# ----------------- TAB 4: ARCHITECTURE & API -----------------
with tab4:
    st.subheader("System Architecture & REST API Guide")
    st.markdown("""
    ### 🏛️ Microservice Architecture
    - **Inference Pipeline**: Feature Engineering $\\rightarrow$ Scikit-Learn `ColumnTransformer` (StandardScaler + OneHotEncoder) $\\rightarrow$ `HistGradientBoostingClassifier` $\\rightarrow$ Cost-Sensitive Threshold Engine.
    - **FastAPI Backend**: Real-time `/predict` and high-throughput `/batch-predict` endpoints.
    - **Streamlit Frontend**: Real-time investigation console, batch upload, analytics and alert monitoring.
    - **Containerization**: Dual Dockerfiles orchestrated with `docker-compose.yml`.

    ### 🔌 API Endpoints
    | Method | Endpoint | Description |
    |---|---|---|
    | `GET` | `/health` | Service health status and threshold check |
    | `GET` | `/model-info` | Active model architecture, hyperparameters, PR-AUC |
    | `POST` | `/predict` | Real-time single transaction scoring |
    | `POST` | `/batch-predict` | High-volume batch transaction evaluation |

    ### 💻 Sample cURL Command
    ```bash
    curl -X POST "http://localhost:8000/predict" \\
         -H "Content-Type: application/json" \\
         -d '{
               "transaction": {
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
               }
             }'
    ```
    """)
