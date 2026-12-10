from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.project import Project
from app.models.user import User
from app.schemas.project import (
    DashboardStats,
    ProjectCreate,
    ProjectDetailResponse,
    ProjectResponse,
    ProjectUpdate,
)
from app.services.analytics import compute_dashboard_stats

router = APIRouter(prefix="/projects", tags=["Projects"])


def _serialize_project(project: Project) -> ProjectResponse:
    tasks = project.tasks or []
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        status=project.status,
        color=project.color,
        owner_id=project.owner_id,
        created_at=project.created_at,
        updated_at=project.updated_at,
        task_count=len(tasks),
        done_count=sum(1 for t in tasks if t.status == "done"),
    )


def get_owned_project(db: Session, project_id: int, user_id: int) -> Project:
    """Fetch a project owned by the given user or raise 404."""
    project = db.scalar(
        select(Project)
        .options(selectinload(Project.tasks))
        .where(Project.id == project_id, Project.owner_id == user_id)
    )
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


@router.get("/stats", response_model=DashboardStats)
def get_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DashboardStats:
    """Return aggregated workspace statistics for the authenticated user."""
    return compute_dashboard_stats(db, current_user.id)


@router.get("", response_model=list[ProjectResponse])
def list_projects(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    q: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ProjectResponse]:
    """List all projects belonging to the authenticated user."""
    stmt = (
        select(Project)
        .options(selectinload(Project.tasks))
        .where(Project.owner_id == current_user.id)
        .order_by(Project.updated_at.desc(), Project.id.desc())
    )
    if status_filter:
        stmt = stmt.where(Project.status == status_filter)
    if q:
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(Project.name.ilike(pattern) | Project.description.ilike(pattern))

    projects = db.scalars(stmt).all()
    return [_serialize_project(project) for project in projects]


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_project(
    payload: ProjectCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ProjectResponse:
    """Create a new workspace project."""
    project = Project(
        name=payload.name.strip(),
        description=payload.description.strip(),
        status=payload.status,
        color=payload.color,
        owner_id=current_user.id,
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return _serialize_project(project)


@router.get("/{project_id}", response_model=ProjectDetailResponse)
def get_project(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ProjectDetailResponse:
    """Fetch a single project and all of its tasks."""
    project = get_owned_project(db, project_id, current_user.id)
    summary = _serialize_project(project)
    return ProjectDetailResponse(**summary.model_dump(), tasks=project.tasks)


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project(
    project_id: int,
    payload: ProjectUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ProjectResponse:
    """Update project metadata or status."""
    project = get_owned_project(db, project_id, current_user.id)
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        setattr(project, field, value.strip() if isinstance(value, str) else value)

    db.commit()
    db.refresh(project)
    return _serialize_project(project)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """Delete a project and cascade-delete its tasks."""
    project = get_owned_project(db, project_id, current_user.id)
    db.delete(project)
    db.commit()
