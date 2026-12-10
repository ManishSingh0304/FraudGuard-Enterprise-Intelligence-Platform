from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.task import TaskResponse

ProjectStatus = Literal["active", "paused", "completed", "archived"]


class ProjectCreate(BaseModel):
    """Payload for creating a new workspace project."""

    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=2000)
    status: ProjectStatus = "active"
    color: str = Field(default="#6366f1", pattern=r"^#[0-9a-fA-F]{6}$")


class ProjectUpdate(BaseModel):
    """Partial update payload for a project."""

    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    status: Optional[ProjectStatus] = None
    color: Optional[str] = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")


class ProjectResponse(BaseModel):
    """Serialized project summary with task counters."""

    id: int
    name: str
    description: str
    status: str
    color: str
    owner_id: int
    created_at: datetime
    updated_at: datetime
    task_count: int = 0
    done_count: int = 0

    model_config = ConfigDict(from_attributes=True)


class ProjectDetailResponse(ProjectResponse):
    """Serialized project including its task list."""

    tasks: list[TaskResponse] = Field(default_factory=list)


class DashboardStats(BaseModel):
    """Aggregated workspace statistics for dashboard KPI cards."""

    total_projects: int
    active_projects: int
    total_tasks: int
    todo_tasks: int
    in_progress_tasks: int
    done_tasks: int
    critical_tasks: int
    completion_rate: float
