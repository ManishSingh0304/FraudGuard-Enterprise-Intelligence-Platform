# PulseBoard — Fullstack Python FastAPI Application

A production-ready Python fullstack workspace application built with **FastAPI**, **SQLAlchemy 2.0**, **Pydantic v2**, **Jinja2 + Tailwind CSS**, **PostgreSQL / SQLite**, **Docker Compose**, **Nginx**, **Kubernetes**, and **GitHub Actions CI/CD**.

## Architecture

- **Backend**: FastAPI (`app/main.py`) with versioned REST endpoints (`/api/v1/auth`, `/api/v1/projects`, `/api/v1/tasks`) and OpenAPI docs (`/docs`).
- **Authentication**: PBKDF2-HMAC-SHA256 salted password hashing + HS256 JWT tokens accepted via both `Authorization: Bearer <token>` and `HttpOnly` session cookies.
- **Database**: SQLAlchemy 2.0 ORM with SQLite (`sqlite:///./pulseboard.db`) for zero-config local development and PostgreSQL 16 (`psycopg2-binary`) in production.
- **Frontend**: Server-rendered Jinja2 templates (`dashboard.html`, `project_detail.html`, `login.html`, `register.html`) with interactive JS client (`app/static/js/app.js`).
- **Deployment**:
  - Multi-stage non-root `Dockerfile` (Gunicorn + Uvicorn workers + `HEALTHCHECK`)
  - `docker-compose.yml` (PostgreSQL 16 + FastAPI + Nginx reverse proxy)
  - `docker-compose.dev.yml` (hot-reload development override)
  - `nginx/nginx.conf` (rate limiting, gzip, security headers, static asset caching)
  - `k8s/` manifests (Namespace, ConfigMap, Secret template, Postgres StatefulSet, App Deployment, Service, Ingress)
  - `.github/workflows/ci-cd.yml` (automated pytest + GHCR Docker image build/push)

## Quickstart (Local Development)

```bash
cd fullstack-fastapi-app
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000` (or `http://localhost:8000/docs` for Swagger UI).
Demo credentials (auto-seeded when `SEED_DEMO_DATA=true`):
- Email: `demo@pulseboard.dev`
- Password: `DemoPassword123!`

## Full Production Deployment (Docker + PostgreSQL + Nginx)

```bash
# Linux / macOS
./scripts/deploy.sh

# Windows PowerShell
.\scripts\deploy.ps1
```

Or manually:

```bash
cp .env.example .env
# Update SECRET_KEY and POSTGRES_PASSWORD in .env
docker compose up -d --build
```

Services will be served through Nginx on `http://localhost`:
- Web Dashboard: `http://localhost/`
- API Docs: `http://localhost/docs`
- Liveness Probe: `http://localhost/health`
- Readiness Probe: `http://localhost/ready`

## Kubernetes Deployment

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
# Create k8s/secret.yaml from k8s/secret.yaml.example with real secrets first
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/postgres.yaml
kubectl apply -f k8s/app.yaml
```

## Running Tests

```bash
pytest
```
