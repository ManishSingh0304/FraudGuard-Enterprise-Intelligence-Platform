.PHONY: dev test docker-up docker-down logs

dev:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

logs:
	docker compose logs -f
