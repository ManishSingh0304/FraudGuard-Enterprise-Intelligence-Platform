# Windows Deployment & Orchestration Script for FraudGuard ML

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "    FraudGuard ML: Windows Deployment Script" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Check if model artifacts exist
if (-not (Test-Path "models_artifacts\best_model.joblib")) {
    Write-Host "Model artifacts not detected. Running training pipeline..." -ForegroundColor Yellow
    python run_pipeline.py
} else {
    Write-Host "Model artifacts detected and ready." -ForegroundColor Green
}

Write-Host ""
Write-Host "Choose action:" -ForegroundColor White
Write-Host "1) Launch FastAPI Server (Port 8000)" -ForegroundColor White
Write-Host "2) Launch Streamlit Dashboard (Port 8501)" -ForegroundColor White
Write-Host "3) Launch Both (API in background, Dashboard in foreground)" -ForegroundColor White
Write-Host "4) Build and Start Docker Compose Containers" -ForegroundColor White
Write-Host "5) Run Full Test Suite (pytest)" -ForegroundColor White

$choice = Read-Host "Select option [1-5]"

switch ($choice) {
    "1" {
        Write-Host "Starting FastAPI..." -ForegroundColor Green
        uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
    }
    "2" {
        Write-Host "Starting Streamlit Dashboard..." -ForegroundColor Green
        streamlit run dashboard\app.py --server.port 8501
    }
    "3" {
        Write-Host "Starting FastAPI in background job..." -ForegroundColor Green
        Start-Process python -ArgumentList "-m uvicorn api.app:app --host 0.0.0.0 --port 8000"
        Write-Host "FastAPI running at http://localhost:8000 (Docs: http://localhost:8000/docs)" -ForegroundColor Cyan
        Write-Host "Starting Streamlit..." -ForegroundColor Green
        streamlit run dashboard\app.py --server.port 8501
    }
    "4" {
        Write-Host "Deploying Docker stack..." -ForegroundColor Green
        docker-compose down
        docker-compose up --build -d
        Write-Host "Containers deployed! Access Dashboard at http://localhost:8501 and API at http://localhost:8000/docs" -ForegroundColor Cyan
    }
    "5" {
        Write-Host "Executing test suite..." -ForegroundColor Green
        python -m pytest tests\ -v
    }
    Default {
        Write-Host "Invalid option selected." -ForegroundColor Red
    }
}
