# 🛡️ FraudGuard Enterprise Intelligence Platform

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning fraud detection platform built for financial transaction risk scoring, imbalanced-class model benchmarking, cost-sensitive threshold analysis, explainable risk drivers, and containerized serving via **FastAPI** and **Streamlit**.

---

## 📑 Table of Contents
1. [Overview & Architecture](#-overview--architecture)
2. [Key Capabilities](#-key-capabilities)
3. [Project Directory Layout](#-project-directory-layout)
4. [Feature Engineering & Fraud Signatures](#-feature-engineering--fraud-signatures)
5. [Model Training & Threshold Optimization](#-model-training--threshold-optimization)
6. [How to Run the Project](#-how-to-run-the-project)
7. [Running the REST API](#-running-the-rest-api)
8. [Interactive Web Dashboard](#-interactive-web-dashboard)
9. [Docker & One-Click Deployment](#-docker--one-click-deployment)
10. [Automated Testing Suite](#-automated-testing-suite)
11. [Production Considerations](#-production-considerations)

---

## 🏛️ Overview & Architecture

In real-world payment environments, fraudulent transactions represent a small fraction of overall volume (2.5% in the default synthetic dataset), making standard accuracy metrics misleading. **FraudGuard** addresses class imbalance by benchmarking multiple classifiers with 5-fold Stratified Cross-Validation on **PR-AUC**, tuning decision boundaries in `[0.05, 0.95]`, quantifying business impact with a financial cost matrix, and serving real-time predictions through a FastAPI microservice and a Streamlit operations console.

```mermaid
flowchart TD
    subgraph Data Layer
        A[Raw Transactions CSV / Synthetic Generator] --> B[Feature Engineering Engine]
        B --> C[ColumnTransformer Preprocessing Pipeline]
    end

    subgraph Modeling & Optimization
        C --> D[Stratified Split & 5-Fold CV]
        D --> E[Champion Selection: RF / HistGBM / LogReg]
        E --> F[Threshold Optimizer & Cost Matrix]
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

- **Realistic Financial Data Synthesis**: Built-in generator (`src/data/generate_data.py`) simulating 30,000 transactions (2.5% fraud ratio by default) across transaction types, merchant categories, channels, device trust scores, and geographic distances.
- **Domain-Specific Feature Engineering**: Derives temporal signals (`hour_of_day`, `day_of_week`, `is_weekend`, `is_night_time`), geographic mismatch (`is_foreign_transaction`), behavioral ratios (`balance_impact_ratio`, `amount_to_age_ratio`), `risk_velocity_score`, and `high_risk_merchant`.
- **Imbalanced-Class Model Benchmarking**: Evaluates `HistGradientBoostingClassifier`, `RandomForestClassifier`, and `LogisticRegression` using 5-fold Stratified Cross-Validation on **PR-AUC** (`average_precision`).
- **Threshold Tuning & Financial Impact**: Searches thresholds across `[0.05, 0.95]` using `f1_optimal` (default in `config/config.yaml`) or `cost_sensitive` optimization, and computes Net Financial Savings from prevented fraud, missed fraud, and investigation costs.
- **Explainable Inference (XAI)**: Generates human-readable risk drivers for every prediction (e.g., balance depletion percentage, country mismatch, distance from home, low device trust, failed auth attempts, off-hours activity).
- **Multi-Tier Policy Routing**: Maps fraud probabilities to actionable tiers configured in `config/config.yaml`:
  - `LOW` (`<= 0.25`): `APPROVE`
  - `MEDIUM` (`<= 0.60`): `STEP_UP_AUTH_2FA`
  - `HIGH` (`<= 0.82`): `MANUAL_REVIEW`
  - `CRITICAL` (`<= 1.00`): `DECLINE_AND_LOCK`
- **Enterprise REST API**: FastAPI service with Pydantic V2 schemas, CORS middleware, `/health`, `/model-info`, `/predict`, `/batch-predict`, and Swagger/ReDoc UIs.
- **Interactive Streamlit Console**: Single-transaction real-time inspector, batch CSV scanner (testable with `sample_transactions_for_upload.csv`), live PR/ROC/confusion-matrix analytics, and built-in API documentation.

---

## 📁 Project Directory Layout

```text
FraudGuard-Enterprise-Intelligence-Platform/
├── api/
│   ├── __init__.py
│   ├── app.py                              # FastAPI production REST API
│   └── schemas.py                          # Pydantic V2 request/response schemas
├── config/
│   └── config.yaml                         # Central config (data, features, models, costs, tiers)
├── dashboard/
│   └── app.py                              # Streamlit analytics & investigation console
├── data/
│   ├── raw/                                # Raw transaction datasets (CSV)
│   └── processed/                          # Stratified train/test splits
├── deployment/
│   ├── Dockerfile.api                      # Container definition for FastAPI
│   ├── Dockerfile.dashboard                # Container definition for Streamlit
│   ├── nginx.conf                          # Optional Nginx reverse proxy config
│   ├── deploy.sh                           # Linux/macOS interactive deployment script
│   └── deploy.ps1                          # Windows PowerShell interactive deployment script
├── models_artifacts/                       # Pre-trained model, preprocessor, metadata & metrics
│   ├── best_model.joblib
│   ├── preprocessor.joblib
│   ├── metadata.json
│   └── metrics.json
├── src/
│   ├── data/
│   │   ├── generate_data.py                # Synthetic payment dataset generator
│   │   └── preprocessor.py                 # Scikit-Learn ColumnTransformer pipeline
│   ├── features/
│   │   └── engineering.py                  # Temporal, behavioral & risk velocity features + XAI
│   ├── models/
│   │   ├── train.py                        # 5-fold CV benchmarking & model training
│   │   ├── evaluate.py                     # PR-AUC, ROC-AUC, threshold search & cost matrix
│   │   └── predict.py                      # Production inference engine & risk tiering
│   └── utils/
│       └── logger.py                       # Standardized logging & YAML config loader
├── tests/
│   ├── test_data.py                        # Data generation & schema tests
│   ├── test_features.py                    # Feature engineering & XAI tests
│   ├── test_model.py                       # Preprocessor & threshold optimization tests
│   └── test_api.py                         # FastAPI TestClient endpoint verification
├── .streamlit/
│   └── config.toml                         # Streamlit headless/theme config for cloud deploy
├── sample_transactions_for_upload.csv      # 50-row sample CSV for Streamlit Batch Scanner
├── start.py                                # Single-command setup + launcher (API + Dashboard)
├── run_pipeline.py                         # End-to-end training & evaluation orchestrator
├── Dockerfile                              # Universal free-tier container (HF Spaces / Render)
├── .dockerignore                           # Docker build exclusions
├── render.yaml                             # Render Free Tier Blueprint (Dashboard + API)
├── docker-compose.yml                      # Dual-service Docker Compose (API + Dashboard)
├── pytest.ini                              # Pytest configuration
├── requirements.txt                        # Python dependencies
├── .env.example                            # Sample environment variables
├── LICENSE                                 # MIT License
└── README.md
```

---

## 🔬 Feature Engineering & Fraud Signatures

Raw transaction payloads (6 numerical + 5 categorical inputs) are enriched into **49 transformed features** (`feature_count: 49` after preprocessing/encoding) including these engineered signals:

| Feature Name | Source | Description & Fraud Rationale |
|---|---|---|
| `hour_of_day`, `day_of_week` | Engineered | Extracted from `timestamp` (with safe fallbacks for real-time payloads). |
| `is_weekend` | Engineered | Binary flag (`1` for Saturday/Sunday). |
| `is_night_time` | Engineered | Binary flag (`1` if hour is `23` or `00`–`05`). |
| `is_foreign_transaction` | Engineered | Binary flag (`1` if `location_country != customer_home_country`). |
| `balance_impact_ratio` | Engineered | $\frac{\text{amount}}{\text{account\_balance\_before} + 1.0}$ — Sudden depletion indicates account drain. |
| `amount_to_age_ratio` | Engineered | $\frac{\text{amount}}{\text{account\_age\_days} + 1.0}$ — Large amounts on new accounts flag mule behavior. |
| `risk_velocity_score` | Engineered | $(\text{failed\_attempts\_last\_24h} \times 1.5) + (1.0 - \text{device\_trust\_score}) \times 2.0$. |
| `high_risk_merchant` | Engineered | Flags `crypto`, `gaming_gambling`, and `luxury_goods`. |

---

## 🎯 Model Training & Threshold Optimization

### Model Selection
`src/models/train.py` evaluates three candidate architectures using 5-fold Stratified Cross-Validation on **PR-AUC**:
- `RandomForestClassifier` (current champion in `models_artifacts/metadata.json` with 5-fold CV PR-AUC `0.9997`)
- `LogisticRegression` (5-fold CV PR-AUC `0.9992`)
- `HistGradientBoostingClassifier` (5-fold CV PR-AUC `0.9967`)

On the 6,000-row stratified test split (`150` fraud / `5,850` legitimate), the saved champion achieves **PR-AUC `1.0`**, **ROC-AUC `1.0`**, **F1 `1.0`**, and **optimal threshold `0.28`**.

### Threshold & Cost Matrix Formula
Candidate thresholds $T \in [0.05, 0.95]$ are evaluated against both F1-score and the Net Financial Value equation:

$$\text{Net Financial Value}(T) = \text{TP}(T) \times (\text{Loss}_{\text{avg}} \times \text{Recovery Rate}) - \text{FN}(T) \times \text{Loss}_{\text{avg}} - \text{FP}(T) \times \text{Cost}_{\text{investigation}}$$

Default `config/config.yaml` cost matrix parameters:
- `avg_fraud_loss`: `\$450.0` (average loss per undetected fraud)
- `investigation_cost`: `\$15.0` (operational friction per false positive alert)
- `fraud_recovery_rate`: `0.90` (fraction of fraud loss prevented upon detection)

---

## 🚀 How to Run the Project

### Option A: Single-Command Setup & Run *(Recommended)*
Ensure **Python 3.10+** is installed, then run one command from the project root:

```bash
python start.py
```

`start.py` automatically handles everything for you:
1. Creates a `.venv` virtual environment (if not already active) and installs `requirements.txt`.
2. Creates `.env` from `.env.example` if missing.
3. Verifies `models_artifacts/` (and runs `run_pipeline.py` automatically if artifacts are missing).
4. Starts **both** the FastAPI REST API (`http://localhost:8000`, Swagger docs at `/docs`) and the Streamlit Dashboard (`http://localhost:8501`).

Useful `start.py` flags:
- `python start.py --train`: Force re-running the ML training pipeline before starting.
- `python start.py --api-only`: Launch only the FastAPI server.
- `python start.py --dashboard-only`: Launch only the Streamlit dashboard.
- `python start.py --test`: Set up the environment and run `pytest`.

---

### Option B: Manual Setup
#### 1. Prerequisites & Environment Setup
Ensure **Python 3.10+** is installed, then clone the repository and set up a virtual environment:

```bash
git clone <your-repo-url>
cd FraudGuard-Enterprise-Intelligence-Platform

# Create virtual environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Activate on Windows (CMD)
venv\Scripts\activate.bat
# Activate on Linux/macOS
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` if you want to customize ports, paths, or log levels:
```bash
cp .env.example .env
```

### 2. Train / Regenerate Model Artifacts *(Optional)*
Pre-trained artifacts are already included in `models_artifacts/`. To regenerate synthetic data, re-run 5-fold CV model selection, and overwrite `models_artifacts/` and `data/`:

```bash
python run_pipeline.py
```

Available CLI flags:
- `--config path/to/config.yaml`: Use a custom YAML configuration (default: `config/config.yaml`).
- `--skip-training`: Skip the training step.

### 3. Start the Application
You can run the **REST API**, the **Streamlit Dashboard**, or **both** in separate terminals:

**Terminal 1 — FastAPI REST Server (Port 8000):**
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — Streamlit Operations Dashboard (Port 8501):**
```bash
streamlit run dashboard/app.py
```

---

## ⚡ Running the REST API

Once Uvicorn is running on port `8000`:
- **Interactive Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc UI**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Health Check**: `GET http://localhost:8000/health`
- **Model Governance Info**: `GET http://localhost:8000/model-info`
- **Single Prediction**: `POST http://localhost:8000/predict`
- **Batch Prediction**: `POST http://localhost:8000/batch-predict`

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

### Example JSON Response
```json
{
  "transaction_id": "TXN_LIVE_001",
  "is_fraud": true,
  "fraud_probability": 0.9412,
  "risk_score": 94,
  "risk_tier": "CRITICAL",
  "recommended_action": "DECLINE_AND_LOCK",
  "tier_color": "#dc3545",
  "decision_threshold_used": 0.28,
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

Open [http://localhost:8501](http://localhost:8501) after starting Streamlit:
- **Real-Time Inspector**: Simulate single transactions with legitimate/fraud presets, adjust the live decision threshold slider, and inspect risk scores and XAI drivers.
- **Batch Scanner**: Upload a CSV (try `sample_transactions_for_upload.csv` in the repo root) or generate synthetic batches on the fly to score and export results.
- **Model Analytics**: Inspect Precision-Recall curves, ROC curves, confusion matrices, and test-set metrics from `models_artifacts/metrics.json`.
- **Architecture & API Docs**: View system architecture and payload examples inside the app.

---

## 🐳 Docker & One-Click Deployment

### Docker Compose (API + Dashboard)
Build and start both `fraudguard-api` (port `8000`) and `fraudguard-dashboard` (port `8501`) with healthchecks and mounted `models_artifacts/`:

```bash
# Build and start containers in background
docker compose up --build -d

# Check container status
docker compose ps

# Follow logs
docker compose logs -f

# Stop and remove containers
docker compose down
```

*(An Nginx reverse-proxy template is also available at `deployment/nginx.conf` if you want to route `/` to the dashboard and `/api/` to FastAPI on port 80.)*

### Free Cloud Deployment (Zero-Cost Options)

This repository is pre-configured for **100% free** cloud hosting:

1. **Streamlit Community Cloud (Free Forever — Dashboard)**
   - Push this repo to GitHub and sign in to [share.streamlit.io](https://share.streamlit.io/).
   - Click **New app**, select your repository/branch, and set **Main file path** to `dashboard/app.py`.
   - Streamlit Cloud automatically installs `requirements.txt` and applies `.streamlit/config.toml`.

2. **Render Free Tier Blueprint (FastAPI Backend API)**
   - Connect your GitHub repository on [render.com](https://render.com/) via **New → Blueprint**.
   - Render reads `render.yaml` and deploys `fraudguard-api` on the `free` plan with `/health` monitoring and automatic redeploys on every `git push`.

3. **Hugging Face Spaces / Docker Free Tiers (Single Container)**
   - Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) using the **Docker** SDK (free 2 vCPU / 16 GB RAM).
   - The root `Dockerfile` exposes port `7860` and defaults to `SERVICE_MODE=dashboard` (set `SERVICE_MODE=api` for API-only or `SERVICE_MODE=both` to run both in one container).

### Interactive Deployment Scripts
If you prefer a guided launcher (automatically trains the model if `models_artifacts/best_model.joblib` is missing):

- **Windows PowerShell**:
  ```powershell
  .\deployment\deploy.ps1
  ```
- **Linux / macOS**:
  ```bash
  chmod +x deployment/deploy.sh
  ./deployment/deploy.sh
  ```

---

## 🧪 Automated Testing Suite

Run the unit and integration test suite using `start.py` or `pytest` (configured via `pytest.ini`):

```bash
python start.py --test
# or, with your virtual environment activated:
python -m pytest tests/ -v
```

Test modules:
- `tests/test_data.py`: Synthetic data generation, schema integrity, and null checks.
- `tests/test_features.py`: Temporal extraction, foreign-country flags, ratio calculations, and XAI risk reasons.
- `tests/test_model.py`: `FraudPreprocessor` output shapes and optimal threshold search.
- `tests/test_api.py`: FastAPI `TestClient` checks for `/health`, `/predict`, and `/batch-predict`.

---

## 🛡️ Production Considerations

1. **Data Drift Monitoring**: Track distribution shifts on incoming numerical features (`amount`, `distance_from_home`, `device_trust_score`) using statistical tests such as Kolmogorov-Smirnov (KS) or PSI.
2. **Label Delay & Retraining**: Payment chargebacks typically settle 30–90 days after transaction time; schedule periodic retraining on rolling verified windows.
3. **API Security**: Before exposing the FastAPI service publicly, enforce authentication (API keys or OAuth2/JWT) and restrict `allow_origins` in `api/app.py`.

---

## 📄 License
This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
