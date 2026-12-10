from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Liveness probe")
def liveness_check() -> dict[str, str]:
    """Verify the application process is responsive."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENV,
    }


@router.get("/ready", summary="Readiness probe")
def readiness_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Verify database connectivity before receiving traffic."""
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connectivity check failed.",
        ) from exc

    return {"status": "ready", "database": "connected"}
