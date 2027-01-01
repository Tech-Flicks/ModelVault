import time

import pytest
from fastapi.testclient import TestClient

from app import db, keys, main

REPO = "Acme/Tiny-GGUF"


def make(client, name="script", **extra):
    r = client.post("/api/keys", json={"name": name, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def script(key):
    """A script: no cookie, and no X-ModelVault header."""
    return TestClient(main.app, headers={"Authorization": f"Bearer {key}"})


@pytest.fixture
def both(client):
    return script(make(client, can_download=True)["key"])


def test_script_finds_queues_and_follows_a_download(client, both, wait):
    found = both.get("/api/hub/search", params={"q": "tiny"}).json()["models"][0]["id"]
    model = both.get(f"/api/hub/models/{found}").json()
    key = next(v["key"] for v in model["variants"] if v["quant"] == "Q4_K_M")
    (job,) = both.post("/api/downloads", json={"repo": found, "variants": [key]}).json()["ids"]
    wait(job, "completed")
    done = both.get(f"/api/downloads/{job}").json()
    assert done["status"] == "completed" and done["username"] == "hari (script)"
    assert both.get("/api/library").json()[0]["quant"] == "Q4_K_M"
    assert both.get("/api/downloads/999").status_code == 404


def test_search_only_key_cannot_touch_the_queue(client):
    only = script(make(client)["key"])
    assert only.get("/api/hub/search").status_code == 200
    assert only.get("/api/downloads").status_code == 200
    body = {"repo": REPO, "variants": ["Tiny-Q4_K_M.gguf"]}
    assert only.post("/api/downloads", json=body).status_code == 403
    assert only.post("/api/downloads/1/cancel").status_code == 403
    assert client.get("/api/downloads").json() == []


def test_keys_open_nothing_but_the_listed_routes(client, both):
    """A new route has to be added here before keys may use it."""
    opened = {
        ("GET", "/api/openapi.json"), ("GET", "/api/hub/search"), ("GET", "/api/hub/resolve"),
        ("GET", "/api/hub/models/{owner}/{name}"), ("GET", "/api/hub/models/{owner}/{name}/readme"),
        ("GET", "/api/hub/models/{owner}/{name}/quantizations"), ("GET", "/api/scores"), ("GET", "/api/leaderboard"),
        ("GET", "/api/downloads"), ("POST", "/api/downloads"), ("GET", "/api/downloads/{job_id}"),
        ("POST", "/api/downloads/{job_id}/schedule"), ("POST", "/api/downloads/{job_id}/{action}"),
        ("GET", "/api/library"), ("GET", "/api/storage"), ("GET", "/api/library/updates/latest"),
    }
    described = {(m.upper(), p) for p, ms in both.get("/api/openapi.json").json()["paths"].items() for m in ms}
    assert described == opened
    both.cookies = client.cookies  # a key must not fall back to someone's session
    for route in main.app.routes:
        for method in getattr(route, "methods", ()):
            path = route.path
            if not path.startswith("/api/") or path.startswith(("/api/auth/", "/api/public/", "/api/health", "/api/{rest")):
                continue
            if (method, path) not in opened:
                url = path.format(owner="a", name="b", job_id=1, share_id=1, user_id=1, key_id=1)
                assert both.request(method, url, json={}).status_code == 403, (method, path)
    assert both.post("/api/auth/password", json={"current": "correct horse", "new": "another one"}).status_code == 403
    assert both.get("/api/auth/state").json()["user"] is None


def test_key_is_shown_once_and_stored_hashed(client):
    made = make(client, " nightly ")
    r = client.get("/api/keys")
    (row,) = r.json()
    assert row["name"] == "nightly" and row["hint"] == made["key"][-4:] and row["last_used_at"] is None
    assert made["key"] not in r.text and made["key"] not in str(db.all("SELECT * FROM api_keys"))
    script(made["key"]).get("/api/storage")
    assert time.time() - client.get("/api/keys").json()[0]["last_used_at"] < 5


def test_wrong_expired_and_deleted_keys_stop_working(client):
    made = make(client, days=1)
    s = script(made["key"])
    assert s.get("/api/storage").status_code == 200
    db.run("UPDATE api_keys SET expires_at = ?", (time.time() - 1,))
    assert s.get("/api/storage").status_code == 401 and client.get("/api/keys").json()[0]["expired"]
    db.run("UPDATE api_keys SET expires_at = NULL")
    assert client.delete(f"/api/keys/{made['id']}").status_code == 200
    r = s.get("/api/storage")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert script("mv_nonsense").get("/api/storage").status_code == 401
    assert client.post("/api/keys", json={"name": "  "}).status_code == 422


def test_keys_belong_to_people(client, monkeypatch):
    guest_id = client.post("/api/users", json={"username": "guest", "password": "longenough"}).json()["id"]
    guest = TestClient(main.app, headers={"X-ModelVault": "1"})
    guest.post("/api/auth/login", json={"username": "guest", "password": "longenough"})
    mine, theirs = make(client, "mine"), make(guest, "theirs")
    assert [k["name"] for k in guest.get("/api/keys").json()] == ["theirs"]
    assert len(client.get("/api/keys").json()) == 2  # an admin sees everyone's
    assert guest.delete(f"/api/keys/{mine['id']}").status_code == 404
    monkeypatch.setattr(keys, "MOST", 1)
    assert guest.post("/api/keys", json={"name": "one more"}).status_code == 409
    client.delete(f"/api/users/{guest_id}")
    assert script(theirs["key"]).get("/api/storage").status_code == 401


def test_a_proxys_own_token_changes_nothing(client):
    """It neither breaks a session nor replaces the header that stops forged requests."""
    client.headers["Authorization"] = "Bearer eyJhbGciOi"
    assert client.get("/api/keys").status_code == 200
    assert client.get("/api/storage").status_code == 200
    del client.headers["X-ModelVault"]
    assert client.post("/api/keys", json={"name": "forged"}).status_code == 403
