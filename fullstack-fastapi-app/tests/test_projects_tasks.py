def _register_and_auth_headers(client, email: str = "builder@example.com") -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Builder User",
            "password": "SecurePassword123!",
        },
    )
    assert resp.status_code == 201
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_project_and_task_crud_lifecycle(client):
    headers = _register_and_auth_headers(client)

    # Create project
    proj_resp = client.post(
        "/api/v1/projects",
        headers=headers,
        json={
            "name": "Deployment Automation",
            "description": "Docker, Nginx, and Kubernetes setup",
            "status": "active",
            "color": "#10b981",
        },
    )
    assert proj_resp.status_code == 201
    project = proj_resp.json()
    project_id = project["id"]
    assert project["name"] == "Deployment Automation"

    # Create tasks
    t1 = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": project_id,
            "title": "Configure Nginx TLS",
            "priority": "critical",
            "status": "todo",
        },
    )
    assert t1.status_code == 201
    task1_id = t1.json()["id"]

    t2 = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "project_id": project_id,
            "title": "Write readiness probe",
            "priority": "high",
            "status": "done",
        },
    )
    assert t2.status_code == 201

    # Update task status
    patch_resp = client.patch(
        f"/api/v1/tasks/{task1_id}",
        headers=headers,
        json={"status": "in_progress"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "in_progress"

    # Filter tasks by status
    filtered = client.get(
        "/api/v1/tasks",
        headers=headers,
        params={"project_id": project_id, "status": "in_progress"},
    )
    assert filtered.status_code == 200
    assert len(filtered.json()) == 1

    # Stats aggregation
    stats_resp = client.get("/api/v1/projects/stats", headers=headers)
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_projects"] == 1
    assert stats["total_tasks"] == 2
    assert stats["done_tasks"] == 1
    assert stats["in_progress_tasks"] == 1
    assert stats["critical_tasks"] == 1
    assert stats["completion_rate"] == 50.0

    # Isolation: another user cannot access the project
    other_headers = _register_and_auth_headers(client, email="other@example.com")
    forbidden_get = client.get(f"/api/v1/projects/{project_id}", headers=other_headers)
    assert forbidden_get.status_code == 404

    # Delete task & project
    del_task = client.delete(f"/api/v1/tasks/{task1_id}", headers=headers)
    assert del_task.status_code == 204
    del_proj = client.delete(f"/api/v1/projects/{project_id}", headers=headers)
    assert del_proj.status_code == 204


def test_web_ssr_routes(client):
    # Unauthenticated visit to / redirects to /login
    anon_home = client.get("/", follow_redirects=False)
    assert anon_home.status_code == 302
    assert anon_home.headers["location"] == "/login"

    login_page = client.get("/login")
    assert login_page.status_code == 200
    assert "PulseBoard" in login_page.text

    # Register via API (sets cookie) and render authenticated dashboard + project page
    headers = _register_and_auth_headers(client, email="webuser@example.com")
    proj = client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "SSR Verification", "description": "Testing HTML views"},
    ).json()

    dashboard_resp = client.get("/")
    assert dashboard_resp.status_code == 200
    assert "SSR Verification" in dashboard_resp.text

    detail_resp = client.get(f"/projects/{proj['id']}")
    assert detail_resp.status_code == 200
    assert "SSR Verification" in detail_resp.text
