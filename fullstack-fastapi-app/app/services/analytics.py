from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.project import Project, Task
from app.schemas.project import DashboardStats


def compute_dashboard_stats(db: Session, owner_id: int) -> DashboardStats:
    """Compute aggregated project and task metrics for a workspace owner."""
    project_rows = db.execute(
        select(Project.status, func.count(Project.id))
        .where(Project.owner_id == owner_id)
        .group_by(Project.status)
    ).all()

    total_projects = sum(count for _, count in project_rows)
    active_projects = sum(count for status, count in project_rows if status == "active")

    task_rows = db.execute(
        select(Task.status, Task.priority, func.count(Task.id))
        .join(Project, Task.project_id == Project.id)
        .where(Project.owner_id == owner_id)
        .group_by(Task.status, Task.priority)
    ).all()

    total_tasks = 0
    todo_tasks = 0
    in_progress_tasks = 0
    done_tasks = 0
    critical_tasks = 0

    for status, priority, count in task_rows:
        total_tasks += count
        if status == "todo":
            todo_tasks += count
        elif status == "in_progress":
            in_progress_tasks += count
        elif status == "done":
            done_tasks += count
        if priority == "critical" and status != "done":
            critical_tasks += count

    completion_rate = round((done_tasks / total_tasks) * 100, 1) if total_tasks > 0 else 0.0

    return DashboardStats(
        total_projects=total_projects,
        active_projects=active_projects,
        total_tasks=total_tasks,
        todo_tasks=todo_tasks,
        in_progress_tasks=in_progress_tasks,
        done_tasks=done_tasks,
        critical_tasks=critical_tasks,
        completion_rate=completion_rate,
    )
