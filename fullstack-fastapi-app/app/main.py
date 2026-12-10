from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.v1 import health
from app.api.v1.router import api_v1_router
from app.core.config import get_settings
from app.core.database import SessionLocal, init_db
from app.core.logging import setup_logging
from app.services.seed import seed_demo_data
from app.web.routes import router as web_router

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize logging, database schema, and optional demo data on startup."""
    settings = get_settings()
    setup_logging(settings.LOG_LEVEL)
    init_db()
    if settings.SEED_DEMO_DATA:
        with SessionLocal() as db:
            seed_demo_data(db)
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI fullstack application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Fullstack Python SaaS Workspace built with FastAPI, SQLAlchemy 2.0, and Jinja2.",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    application.include_router(health.router)
    application.include_router(api_v1_router)
    application.include_router(web_router)

    return application


app = create_app()
