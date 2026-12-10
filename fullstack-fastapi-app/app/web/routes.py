from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_optional_user
from app.core.config import get_settings
from app.core.database import get_db
from app.models.project import Project, Task
from app.models.user import User
from app.services.analytics import compute_dashboard_stats
from app.services.seed import DEMO_EMAIL, DEMO_PASSWORD

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(include_in_schema=False)


def _base_context(request: Request, user: Optional[User]) -> dict:
    settings = get_settings()
    return {
        "request": request,
        "app_name": settings.APP_NAME,
        "app_version": settings.APP_VERSION,
        "user": user,
    }


@router.get("/", response_class=HTMLResponse)
def dashboard_page(
    request: Request,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    """Render main workspace dashboard or redirect unauthenticated visitors to login."""
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    stats = compute_dashboard_stats(db, current_user.id)
    projects = db.scalars(
        select(Project)
        .options(selectinload(Project.tasks))
        .where(Project.owner_id == current_user.id)
        .order_by(Project.updated_at.desc(), Project.id.desc())
    ).all()
    recent_tasks = db.scalars(
        select(Task)
        .join(Project, Task.project_id == Project.id)
        .where(Project.owner_id == current_user.id)
        .order_by(Task.id.desc())
        .limit(20)
    ).all()

    context = _base_context(request, current_user)
    context.update(
        {
            "stats": stats,
            "projects": projects,
            "tasks": recent_tasks,
            "active_nav": "dashboard",
        }
    )
    return templates.TemplateResponse(request, "dashboard.html", context)


@router.get("/projects/{project_id}", response_class=HTMLResponse)
def project_detail_page(
    project_id: int,
    request: Request,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    """Render single project Kanban/list view."""
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    project = db.scalar(
        select(Project)
        .options(selectinload(Project.tasks))
        .where(Project.id == project_id, Project.owner_id == current_user.id)
    )
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")

    context = _base_context(request, current_user)
    context.update(
        {
            "project": project,
            "active_nav": "dashboard",
        }
    )
    return templates.TemplateResponse(request, "project_detail.html", context)


@router.get("/login", response_class=HTMLResponse)
def login_page(
    request: Request,
    current_user: Optional[User] = Depends(get_optional_user),
):
    """Render the sign-in page."""
    if current_user is not None:
        return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

    context = _base_context(request, None)
    context.update(
        {
            "demo_email": DEMO_EMAIL,
            "demo_password": DEMO_PASSWORD,
        }
    )
    return templates.TemplateResponse(request, "login.html", context)


@router.get("/register", response_class=HTMLResponse)
def register_page(
    request: Request,
    current_user: Optional[User] = Depends(get_optional_user),
):
    """Render the registration page."""
    if current_user is not None:
        return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

    return templates.TemplateResponse(request, "register.html", _base_context(request, None))
