# 🛡️ FraudGuard ML: Enterprise Fraud Detection System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, production-grade Machine Learning fraud detection platform built for high-throughput financial transaction processing, cost-sensitive threshold optimization, explainable risk scoring, and zero-downtime microservice deployment.

---

## 📑 Table of Contents
1. [Overview & Architecture](#-overview--architecture)
2. [Key Capabilities](#-key-capabilities)
3. [Project Directory Layout](#-project-directory-layout)
4. [Feature Engineering & Fraud Signatures](#-feature-engineering--fraud-signatures)
5. [Model Training & Cost-Sensitive Optimization](#-model-training--cost-sensitive-optimization)
6. [Quickstart Guide](#-quickstart-guide)
7. [Running the REST API](#-running-the-rest-api)
8. [Interactive Web Dashboard](#-interactive-web-dashboard)
9. [Docker & Containerized Deployment](#-docker--containerized-deployment)
10. [Automated Testing Suite](#-automated-testing-suite)
11. [Production Considerations](#-production-considerations)

---

## 🏛️ Overview & Architecture

In real-world payment environments, fraudulent transactions represent a minute fraction of overall volume (typically 0.1% to 2.5%), making standard accuracy metrics deceptive. **FraudGuard ML** directly addresses class imbalance, optimizes decision boundaries using Precision-Recall (PR-AUC) and business financial loss matrices, and delivers sub-50ms inference via FastAPI alongside an interactive investigation dashboard in Streamlit.

```mermaid
flowchart TD
    subgraph Data Layer
        A[Raw Transactions CSV / Ingestion Stream] --> B[Feature Engineering Engine]
        B --> C[ColumnTransformer Preprocessing Pipeline]
    end

    subgraph Modeling & Optimization
        C --> D[Stratified Split & CV Tuning]
        D --> E[HistGradientBoosting Champion Model]
        E --> F[Cost-Sensitive Threshold Optimizer]
        F --> G[(Serialized Artifacts: Model, Preprocessor, Metadata)]
    end

    subgraph Serving & Applications
        G --> H[FastAPI REST Microservice: /predict & /batch-predict]
        G --> I[Streamlit Interactive Operations Dashboard]
        H --> J[Payment Gateways / Banking Core]
        I --> K[Fraud Analysts & Risk Teams]
    end
```

---

## 🌟 Key Capabilities

- **Realistic Financial Data Synthesis**: Built-in generator simulating authentic financial distributions (amounts, account tenure, velocity bursts, account takeover patterns, foreign swipe anomalies).
- **Domain-Specific Feature Engineering**: Temporal cycles (hour, night-time flags), geographical distance delta, balance-depletion ratios, authentication failure velocity, and high-risk merchant categories.
- **Extreme Imbalance Optimization**: Utilizes `HistGradientBoostingClassifier` with balanced class weights, optimizing PR-AUC rather than misleading ROC-AUC or standard accuracy.
- **Cost-Sensitive Decision Boundary**: Computes the optimal threshold $T^*$ that maximizes Net Dollar Financial Savings (prevented fraud value minus investigation/friction expenses).
- **Explainable Inference (XAI)**: Generates human-readable risk drivers for every transaction (e.g., *"Depletes 85% of balance"*, *"Geographic mismatch: US vs NG"*, *"Multiple authentication failures"*).
- **Multi-Tier Policy Routing**: Categorizes transactions into `LOW` (Approve), `MEDIUM` (Trigger 2FA), `HIGH` (Manual Review), and `CRITICAL` (Decline & Freeze Account).
- **Enterprise REST API**: Built on FastAPI with strict Pydantic schemas, OpenAPI Swagger documentation, and batch processing.
- **Interactive UI**: Streamlit application with single-transaction simulations, batch CSV scanning, and live PR/ROC curve diagnostics.
- **Production Containerization**: Multi-service `docker-compose.yml` with healthchecks and isolated networking.

---

## 📁 Project Directory Layout

```
Fraud Detection/
├── config/
│   └── config.yaml             # Central configuration (hyperparams, costs, paths)
├── data/
│   ├── raw/                    # Raw transaction datasets (CSV)
│   └── processed/              # Stratified train/test splits
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── generate_data.py    # Realistic synthetic payment generator
│   │   └── preprocessor.py     # Scikit-Learn ColumnTransformer pipeline
│   ├── features/
│   │   └── engineering.py      # Behavioral, temporal & risk velocity features
│   ├── models/
│   │   ├── train.py            # Model training & CV benchmark selector
│   │   ├── evaluate.py         # PR-AUC, ROC-AUC, threshold optimizer & cost matrix
│   │   └── predict.py          # Production inference engine & risk tiering
│   └── utils/
│       └── logger.py           # Standardized logging & YAML configuration loader
├── api/
│   ├── app.py                  # FastAPI production REST API
│   └── schemas.py              # Pydantic V2 validation schemas
├── dashboard/
│   └── app.py                  # Streamlit analytics & investigation console
├── tests/
│   ├── test_data.py            # Data generation & schema tests
│   ├── test_features.py        # Feature engineering logic tests
│   ├── test_model.py           # Model pipeline & threshold search tests
│   └── test_api.py             # FastAPI TestClient endpoints verification
├── deployment/
│   ├── Dockerfile.api          # Container definition for FastAPI
│   ├── Dockerfile.dashboard    # Container definition for Streamlit
│   ├── nginx.conf              # Reverse proxy configuration
│   ├── deploy.sh               # Unix/macOS one-click deployment script
│   └── deploy.ps1              # Windows PowerShell deployment script
├── models_artifacts/           # Persisted joblib models, preprocessors & metadata
├── run_pipeline.py             # Master orchestrator script
├── docker-compose.yml          # Dual-service Docker Compose configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Sample environment variables
└── README.md                   # Full system documentation
```

---

## 🔬 Feature Engineering & Fraud Signatures

Raw transactions are enriched into model-ready numerical and categorical signals:

| Feature Name | Source | Description & Fraud Rationale |
|---|---|---|
| `balance_impact_ratio` | Engineered | $\frac{\text{amount}}{\text{account\_balance\_before} + 1.0}$ — Sudden depletion indicates account drain. |
| `is_night_time` | Engineered | Binary flag ($1$ if hour is between 23:00 and 06:00). High correlation with illicit nocturnal transfers. |
| `is_foreign_transaction` | Engineered | Binary flag ($1$ if transaction country $\neq$ customer home country). Stolen card/credential signature. |
| `risk_velocity_score` | Engineered | Weighted interaction: $(\text{fails} \times 1.5) + (1.0 - \text{device\_trust}) \times 2.0$. |
| `amount_to_age_ratio` | Engineered | $\frac{\text{amount}}{\text{account\_age\_days} + 1.0}$ — High amounts on infant accounts flag mule behavior. |
| `high_risk_merchant` | Engineered | Flags merchants in crypto, gambling, and high-end luxury categories. |

---

## 🎯 Model Training & Cost-Sensitive Optimization

### Model Selection
Candidate architectures (`HistGradientBoostingClassifier`, `RandomForestClassifier`, and `LogisticRegression`) are evaluated using 5-fold Stratified Cross-Validation on the training split using **PR-AUC (Average Precision)**.

### Threshold Optimization Formula
Default $0.50$ thresholds are sub-optimal for asymmetric fraud costs. FraudGuard evaluates candidate thresholds $T \in [0.05, 0.95]$ against the business net savings equation:

$$\text{Net Financial Value}(T) = \text{TP}(T) \times (\text{Loss}_{\text{avg}} \times \text{Recovery Rate}) - \text{FN}(T) \times \text{Loss}_{\text{avg}} - \text{FP}(T) \times \text{Cost}_{\text{investigation}}$$

Where:
- $\text{Loss}_{\text{avg}} = \$450$ (average monetary loss per undetected fraud)
- $\text{Cost}_{\text{investigation}} = \$15$ (operational cost/friction per false positive alert)
- $\text{Recovery Rate} = 0.90$ (preventable fraud value upon detection)

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Environment Setup
Clone the repository and ensure Python 3.10+ is installed:
```bash
# Optional: create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Execute End-to-End Pipeline
Run the master pipeline script to generate data, train models, select the champion, tune decision boundaries, and save artifacts:
```bash
python run_pipeline.py
```

---

## ⚡ Running the REST API

Launch the FastAPI production server:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

- **Interactive Swagger Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative ReDoc UI**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Health Endpoint**: `GET http://localhost:8000/health`
- **Model Metadata**: `GET http://localhost:8000/model-info`

### Sample Prediction Request (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "transaction": {
         "transaction_id": "TXN_LIVE_001",
         "customer_id": "CUST_991823",
         "amount": 2750.00,
         "transaction_type": "TRANSFER",
         "merchant_category": "crypto",
         "channel": "web",
         "location_country": "NG",
         "customer_home_country": "US",
         "distance_from_home": 9100.0,
         "device_trust_score": 0.12,
         "failed_attempts_last_24h": 3,
         "account_balance_before": 3000.00,
         "account_age_days": 14
       }
     }'
```

### Sample JSON Response
```json
{
  "transaction_id": "TXN_LIVE_001",
  "is_fraud": true,
  "fraud_probability": 0.9412,
  "risk_score": 94,
  "risk_tier": "CRITICAL",
  "recommended_action": "DECLINE_AND_LOCK",
  "tier_color": "#dc3545",
  "decision_threshold_used": 0.42,
  "risk_factors": [
    "High balance impact: Transaction ($2,750.00) depletes 91.7% of current balance.",
    "Geographic mismatch: Transaction originated from NG, customer home is US.",
    "Significant distance from home: 9,100.0 km away from registered residence.",
    "Unrecognized/low-trust device: Trust score is 0.12 (high fraud correlation).",
    "Multiple authentication failures: 3 failed attempts detected in the last 24 hours.",
    "High-risk merchant industry: 'crypto' category has elevated chargeback and fraud rate.",
    "Large liquid outflow: TRANSFER of $2,750.00 carries elevated transfer risk."
  ]
}
```

---

## 📊 Interactive Web Dashboard

Launch the Streamlit Operations Console:
```bash
streamlit run dashboard/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser:
- **⚡ Real-Time Inspector**: Test single transactions with preset fraud/legit scenarios, inspect risk dials, and review explainability drivers.
- **📁 Batch Scanner**: Upload transaction CSV files or generate live synthetic batches to download color-coded fraud reports.
- **📊 Model Analytics**: Inspect live Precision-Recall curves, ROC curves, confusion matrices, and test-set performance metrics.
- **⚙️ Architecture & API Docs**: Built-in developer guide and integration instructions.

---

## 🐳 Docker & Containerized Deployment

Deploy the entire stack (FastAPI Backend + Streamlit Dashboard) with Docker Compose:

```bash
# Build and start services in background
docker-compose up --build -d

# Verify container health
docker-compose ps

# View service logs
docker-compose logs -f
```

- **Dashboard Port**: `http://localhost:8501`
- **FastAPI Port**: `http://localhost:8000` (Docs: `http://localhost:8000/docs`)

To shut down:
```bash
docker-compose down
```

---

## 🧪 Automated Testing Suite

Execute comprehensive unit and integration tests across data generation, feature pipelines, model scoring, and API routes:

```bash
python -m pytest tests/ -v
```

Output highlights:
- `test_data.py`: Validates synthetic distributions, schema integrity, and absence of nulls.
- `test_features.py`: Tests temporal extraction, foreign country flags, ratio calculations, and explainability strings.
- `test_model.py`: Tests Preprocessor transformation shapes and optimal threshold search.
- `test_api.py`: Validates FastAPI `/health`, `/predict`, and `/batch-predict` endpoints.

---

## 🛡️ Production Considerations

1. **Model Drift Monitoring**: Implement Kolmogorov-Smirnov (KS) tests on incoming continuous features (`amount`, `distance_from_home`, `device_trust_score`) to detect distribution drift.
2. **Concept Drift / Label Delay**: In financial systems, fraud chargebacks take 30-90 days to settle. Re-train models periodically using rolling historical windows.
3. **Latency Benchmarking**: The Scikit-Learn `HistGradientBoostingClassifier` executes vectorized transformations in $< 15\text{ms}$ per request, supporting up to 500+ requests/sec on single-node instances.
4. **Security & Authentication**: When exposing the API externally, integrate API key headers (`X-API-Key`) or OAuth2 JWT bearer tokens as configured in `.env`.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
