#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "    FraudGuard ML: Enterprise Deployment Automation"
echo "=========================================================="

# Check if model artifacts exist, otherwise run pipeline
if [ ! -f "models_artifacts/best_model.joblib" ]; then
    echo "Model artifacts not detected. Running ML Training Pipeline..."
    python run_pipeline.py
else
    echo "Existing model artifacts verified."
fi

# Ask deployment target
echo ""
echo "Select deployment option:"
echo "1) Start local FastAPI server (Port 8000) and Streamlit Dashboard (Port 8501)"
echo "2) Build and launch Docker Compose multi-container stack"
echo "3) Run complete automated test suite"
read -p "Enter choice [1-3]: " choice

case $choice in
    1)
        echo "Starting FastAPI server in background..."
        uvicorn api.app:app --host 0.0.0.0 --port 8000 &
        API_PID=$!
        echo "FastAPI running (PID: $API_PID) at http://localhost:8000"
        echo "Starting Streamlit Dashboard..."
        streamlit run dashboard/app.py --server.port 8501
        ;;
    2)
        echo "Building and launching Docker containers..."
        docker-compose down
        docker-compose up --build -d
        echo "Docker stack is live!"
        echo " -> API Docs:   http://localhost:8000/docs"
        echo " -> Dashboard:  http://localhost:8501"
        ;;
    3)
        echo "Running Pytest suite..."
        python -m pytest tests/ -v
        ;;
    *)
        echo "Invalid selection. Exiting."
        exit 1
        ;;
esac
