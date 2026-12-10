import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.models.project import Project, Task
from app.models.user import User

logger = logging.getLogger(__name__)

DEMO_EMAIL = "demo@pulseboard.dev"
DEMO_PASSWORD = "DemoPassword123!"


def seed_demo_data(db: Session) -> None:
    """Populate initial demo account, projects, and tasks if database is empty."""
    existing_user = db.scalar(select(User).where(User.email == DEMO_EMAIL))
    if existing_user is not None:
        return

    demo_user = User(
        email=DEMO_EMAIL,
        full_name="Alex Rivera",
        hashed_password=hash_password(DEMO_PASSWORD),
        role="admin",
        is_active=True,
    )
    db.add(demo_user)
    db.flush()

    platform_project = Project(
        name="Cloud Infrastructure Rollout",
        description="Production Kubernetes cluster, TLS ingress, and PostgreSQL failover setup.",
        status="active",
        color="#6366f1",
        owner_id=demo_user.id,
    )
    api_project = Project(
        name="FastAPI Core Gateway v2",
        description="REST API hardening, OpenAPI schema governance, and rate limiting.",
        status="active",
        color="#10b981",
        owner_id=demo_user.id,
    )
    design_project = Project(
        name="Customer Portal Refresh",
        description="Unified dashboard UX, dark mode accessibility, and interactive workflows.",
        status="completed",
        color="#f59e0b",
        owner_id=demo_user.id,
    )
    db.add_all([platform_project, api_project, design_project])
    db.flush()

    tasks = [
        Task(
            project_id=platform_project.id,
            title="Configure Nginx reverse proxy & security headers",
            description="Enable gzip, HSTS, X-Frame-Options, and upstream keepalive pooling.",
            status="done",
            priority="high",
            due_date="2026-12-10",
        ),
        Task(
            project_id=platform_project.id,
            title="Set up Kubernetes liveness and readiness probes",
            description="Wire /health and /ready endpoints into k8s deployment manifests.",
            status="in_progress",
            priority="critical",
            due_date="2026-12-12",
        ),
        Task(
            project_id=platform_project.id,
            title="Verify PostgreSQL automated backups",
            description="Test pg_dump restore procedure on staging StatefulSet volume.",
            status="todo",
            priority="high",
            due_date="2026-12-15",
        ),
        Task(
            project_id=api_project.id,
            title="Enforce strict Pydantic v2 request validation",
            description="Validate payload bounds and normalize incoming user emails.",
            status="done",
            priority="medium",
            due_date="2026-12-08",
        ),
        Task(
            project_id=api_project.id,
            title="Add GitHub Actions CI/CD Docker publish workflow",
            description="Run pytest suite before pushing tagged container images to GHCR.",
            status="in_progress",
            priority="high",
            due_date="2026-12-14",
        ),
        Task(
            project_id=design_project.id,
            title="Ship responsive mobile workspace navigation",
            description="Ensure dashboard cards and modals adapt cleanly across viewports.",
            status="done",
            priority="medium",
            due_date="2026-12-05",
        ),
    ]
    db.add_all(tasks)
    db.commit()
    logger.info("Seeded demo workspace data for %s", DEMO_EMAIL)
