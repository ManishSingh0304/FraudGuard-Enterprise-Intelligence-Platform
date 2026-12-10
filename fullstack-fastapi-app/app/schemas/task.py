from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

TaskStatus = Literal["todo", "in_progress", "done"]
TaskPriority = Literal["low", "medium", "high", "critical"]


class TaskCreate(BaseModel):
    """Payload for creating a new task inside a project."""

    project_id: int
    title: str = Field(..., min_length=2, max_length=160)
    description: str = Field(default="", max_length=2000)
    status: TaskStatus = "todo"
    priority: TaskPriority = "medium"
    due_date: Optional[str] = Field(default=None, max_length=32)


class TaskUpdate(BaseModel):
    """Partial update payload for an existing task."""

    title: Optional[str] = Field(default=None, min_length=2, max_length=160)
    description: Optional[str] = Field(default=None, max_length=2000)
    status: Optional[TaskStatus] = None
    priority: Optional[TaskPriority] = None
    due_date: Optional[str] = Field(default=None, max_length=32)


class TaskResponse(BaseModel):
    """Serialized task response."""

    id: int
    project_id: int
    title: str
    description: str
    status: str
    priority: str
    due_date: Optional[str]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
