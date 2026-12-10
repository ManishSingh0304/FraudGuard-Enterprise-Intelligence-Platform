$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Write-Host "Creating .env from .env.example..." -ForegroundColor Cyan
    Copy-Item ".env.example" ".env"
}

Write-Host "Building and starting PulseBoard stack (PostgreSQL + FastAPI + Nginx)..." -ForegroundColor Cyan
docker compose up -d --build

Write-Host "Waiting for readiness probe at http://localhost/ready..." -ForegroundColor Cyan
for ($i = 0; $i -lt 20; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://localhost/ready" -TimeoutSec 2
        if ($resp.status -eq "ready") {
            Write-Host "PulseBoard is live at http://localhost (API docs: http://localhost/docs)" -ForegroundColor Green
            exit 0
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}

Write-Host "Containers are starting. Check logs with: docker compose logs -f" -ForegroundColor Yellow
