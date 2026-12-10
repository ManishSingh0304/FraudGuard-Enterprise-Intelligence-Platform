def test_register_login_me_and_logout(client):
    register_resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "full_name": "Alice Tester",
            "password": "StrongPassword123!",
        },
    )
    assert register_resp.status_code == 201
    token_data = register_resp.json()
    assert token_data["token_type"] == "bearer"
    assert token_data["user"]["email"] == "alice@example.com"
    access_token = token_data["access_token"]

    # Duplicate registration fails with 409
    dup_resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "full_name": "Alice Duplicate",
            "password": "StrongPassword123!",
        },
    )
    assert dup_resp.status_code == 409

    # Bearer token works on /me
    me_resp = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["full_name"] == "Alice Tester"

    # Wrong password rejected
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # Valid login sets cookie and returns token
    good_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "StrongPassword123!"},
    )
    assert good_login.status_code == 200
    assert "pulseboard_token" in good_login.cookies

    # Logout clears session cookie
    logout_resp = client.post("/api/v1/auth/logout")
    assert logout_resp.status_code == 200
