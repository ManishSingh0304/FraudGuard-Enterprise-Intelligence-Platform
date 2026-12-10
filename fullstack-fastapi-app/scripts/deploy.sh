#!/usr/bin/env bash
set -euo pipefail

if [ ! -f .env ]; then
  echo "Creating .env from .env.example..."
  cp .env.example .env
fi

echo "Building and starting PulseBoard stack (PostgreSQL + FastAPI + Nginx)..."
docker compose up -d --build

echo "Waiting for health check..."
for i in $(seq 1 20); do
  if curl -fsS http://localhost/ready >/dev/null 2>&1; then
    echo "PulseBoard is live at http://localhost (API docs: http://localhost/docs)"
    exit 0
  fi
  sleep 2
done

echo "Deployment started, check logs with: docker compose logs -f"
