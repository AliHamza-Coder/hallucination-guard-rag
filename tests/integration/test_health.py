from fastapi.testclient import TestClient

from app.main import create_app


def test_health(settings):
    with TestClient(create_app(settings)) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
