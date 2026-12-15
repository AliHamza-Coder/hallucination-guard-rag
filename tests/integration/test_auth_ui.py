from __future__ import annotations

HEADERS = {"X-API-Key": "test-key"}


def _login(client, key: str = "test-key"):
    return client.post(
        "/ui/login",
        data={"api_key": key},
        follow_redirects=False,
    )


def test_ui_redirects_to_login_without_session(client):
    response = client.get("/ui/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/ui/login"


def test_login_page_is_served(client):
    response = client.get("/ui/login")
    assert response.status_code == 200
    assert "Sign in" in response.text


def test_login_sets_a_signed_httponly_cookie(client):
    response = _login(client)
    assert response.status_code == 303
    cookie = response.headers["set-cookie"].lower()
    assert "cai_session=" in cookie
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    assert "path=/" in cookie

    # The cookie authenticates the browser without an API key header.
    assert client.get("/capabilities").status_code == 200
    page = client.get("/ui/", follow_redirects=False)
    assert page.status_code == 200
    assert "Company AI" in page.text


def test_login_rejects_the_wrong_key(client):
    response = _login(client, "wrong-key")
    assert response.status_code == 401
    assert "Invalid API key" in response.text
    assert client.get("/capabilities").status_code == 401


def test_tampered_cookie_is_rejected(client):
    client.cookies.set("cai_session", "not-a-valid-token")
    assert client.get("/conversations").status_code == 401
    assert client.get("/ui/", follow_redirects=False).status_code == 303


def test_tenant_cookie_is_rejected_when_multi_tenancy_is_disabled(client, settings):
    from app.api.auth import issue_session

    client.cookies.set("cai_session", issue_session(settings, "tenant-a"))
    assert client.get("/capabilities").status_code == 401


def test_header_auth_still_works(client):
    assert client.get("/capabilities", headers=HEADERS).status_code == 200


def test_logout_clears_the_cookie(client):
    assert _login(client).status_code == 303
    assert client.get("/capabilities").status_code == 200

    logout = client.post("/ui/logout", follow_redirects=False)
    assert logout.status_code == 303
    assert client.get("/capabilities").status_code == 401
    assert client.get("/ui/", follow_redirects=False).status_code == 303


def test_static_assets_are_served(client):
    script = client.get("/ui/static/app.js")
    assert script.status_code == 200
    assert "use strict" in script.text

    styles = client.get("/ui/static/styles.css")
    assert styles.status_code == 200
    assert ".sidebar" in styles.text


def test_settings_panel_is_served_with_an_upload_entry(client):
    assert _login(client).status_code == 303
    page = client.get("/ui/", follow_redirects=False)
    assert page.status_code == 200
    assert 'id="toggle-settings"' in page.text
    assert 'id="settings-panel"' in page.text
    assert 'id="settings-file-input"' in page.text
    assert 'id="kb-stats"' in page.text
    assert 'id="runtime-settings"' in page.text
