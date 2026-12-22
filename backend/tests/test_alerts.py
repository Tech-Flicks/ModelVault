import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import alerts, config, db, hub, library, main, watch

from .test_app import REPO, add

KEY = f"{REPO}/Tiny-Q4_K_M.gguf"


class Services:
    """Stands in for Discord, ntfy and Unraid. `answer` replaces the normal reply with (status, body, headers)."""

    def __init__(self):
        self.got: list[tuple[str, dict, dict]] = []
        self.answer = None
        services = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                services.got.append((self.path, body, {k.lower(): v for k, v in self.headers.items()}))
                if services.answer:
                    status, reply, headers = services.answer
                elif self.path.startswith("/api/webhooks/"):
                    status, reply, headers = 204, None, {}
                elif self.path == "/graphql":
                    status, reply, headers = 200, {"data": {"createNotification": {"id": "x:1"}}}, {}
                else:
                    status, reply, headers = 200, {"id": "abc", "event": "message"}, {}
                data = b"" if reply is None else json.dumps(reply).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def wait(self, n):
        end = time.time() + 10
        while len(self.got) < n:
            assert time.time() < end, self.got
            time.sleep(0.01)
        return self.got

    def quiet(self):
        """Nothing (more) arrives once everything that was waiting has been handled."""
        before = len(self.got)
        time.sleep(0.2)
        return len(self.got) == before


@pytest.fixture
def services(monkeypatch):
    s = Services()
    monkeypatch.setattr(alerts, "DISCORD", re.compile(re.escape(s.url) + r"/api/webhooks/\d+/[\w-]+"))
    yield s
    s.server.shutdown()
    s.server.server_close()


@pytest.fixture
def ntfy(client, services):
    assert client.put("/api/alerts/ntfy", json={"url": services.url + "/vault"}).status_code == 200
    services.got.clear()
    return services


def test_only_admins_manage_alerts(client):
    client.post("/api/users", json={"username": "guest", "password": "longenough"})
    guest = TestClient(main.app, headers={"X-ModelVault": "1"})
    guest.post("/api/auth/login", json={"username": "guest", "password": "longenough"})
    assert guest.get("/api/alerts").status_code == 403
    assert guest.put("/api/alerts", json={"failed": False}).status_code == 403
    assert guest.put("/api/alerts/ntfy", json={"url": "https://ntfy.sh/x"}).status_code == 403
    assert guest.post("/api/alerts/ntfy/test").status_code == 403
    assert guest.delete("/api/alerts/ntfy").status_code == 403


def test_every_channel_gets_a_test_message_and_keeps_its_secret(client, services):
    assert client.put("/api/alerts/discord", json={"url": services.url + "/api/webhooks/12/hook-secret"}).status_code == 200
    assert client.put("/api/alerts/ntfy", json={"url": services.url + "/vault/", "secret": "tk_secret"}).status_code == 200
    assert client.put("/api/alerts/unraid", json={"url": services.url + "/", "secret": "key-secret"}).status_code == 200
    (discord, ntfy, unraid) = services.got
    assert discord[0] == "/api/webhooks/12/hook-secret" and discord[1]["allowed_mentions"] == {"parse": []}
    assert ntfy[0] == "/" and ntfy[1]["topic"] == "vault" and ntfy[2]["authorization"] == "Bearer tk_secret"
    assert unraid[0] == "/graphql" and unraid[2]["x-api-key"] == "key-secret"
    assert unraid[1]["variables"]["input"]["importance"] == "INFO"

    for path in ("/api/alerts", "/api/settings"):
        assert "secret" not in client.get(path).text and "webhooks" not in client.get(path).text
    channels = client.get("/api/alerts").json()["channels"]
    assert channels["discord"] == {"url": None, "hint": "…cret", "insecure": False, "error": None}
    assert channels["ntfy"]["url"] == services.url + "/vault"

    client.delete("/api/alerts/discord")
    assert "discord" not in client.get("/api/alerts").json()["channels"]
    assert client.post("/api/alerts/discord/test").status_code == 404


def test_saved_secret_only_goes_to_its_own_address(client, services):
    url = services.url + "/vault"
    client.put("/api/alerts/ntfy", json={"url": url, "secret": "tk_secret"})
    client.put("/api/alerts/ntfy", json={"url": url})
    client.put("/api/alerts/ntfy", json={"url": services.url + "/other"})
    assert [h.get("authorization") for _, _, h in services.got] == ["Bearer tk_secret", "Bearer tk_secret", None]
    client.put("/api/alerts/unraid", json={"url": services.url, "secret": "k"})
    assert client.put("/api/alerts/unraid", json={"url": services.url + "/graphql"}).status_code == 200
    assert client.put("/api/alerts/unraid", json={"url": "http://127.0.0.1:1"}).status_code == 422


@pytest.mark.parametrize("name, url", [
    ("ntfy", "ntfy.sh/topic"), ("ntfy", "https://ntfy.sh"), ("ntfy", "https://ntfy.sh/a/b"), ("ntfy", "file:///etc/passwd"),
    ("ntfy", "http://host:99999/x"), ("unraid", "http://tower/Settings"), ("unraid", "http://tower"),
])
def test_bad_addresses_are_refused(client, name, url):
    assert client.put(f"/api/alerts/{name}", json={"url": url}).status_code == 422
    assert client.get("/api/alerts").json()["channels"] == {}


def test_discord_addresses():
    good = "https://discord.com/api/webhooks/123/ab-C_d"
    for url in (good, good + "?thread_id=9", good.replace("discord.com", "ptb.discord.com"), good.replace("/api/", "/api/v10/")):
        assert alerts.DISCORD.fullmatch(url)
    for url in (good.replace("discord.com", "discord.com.evil.io"), good.replace("https", "http"), good + "/../x", good + "\n"):
        assert not alerts.DISCORD.fullmatch(url)


@pytest.mark.parametrize("name, answer, words", [
    ("discord", (404, {"message": "Unknown Webhook"}, {}), "does not know this webhook"),
    ("discord", (400, {"message": "Needs a thread name"}, {}), "Needs a thread name"),
    ("ntfy", (403, {"error": "forbidden"}, {}), "access token"),
    ("ntfy", (200, None, {}), "does not answer like an ntfy server"),
    ("ntfy", (429, {}, {"retry-after": "5"}), "too many"),
    ("unraid", (302, None, {"location": "https://tower.local/graphql"}), "Use https://tower.local instead"),
    ("unraid", (200, {"errors": [{"message": "API key validation failed", "extensions": {"code": "UNAUTHENTICATED"}}]}, {}), "rejected"),
    ("unraid", (200, {"errors": [{"message": "Forbidden resource", "extensions": {"code": "FORBIDDEN"}}], "data": None}, {}), "may not create"),
    ("unraid", (200, {"errors": [{"error": {"name": "InternalError", "message": "Graphql is offline."}}]}, {}), "not running"),
    ("unraid", (404, None, {}), "7.2 or newer"),
])
def test_a_channel_that_does_not_work_is_not_saved(client, services, name, answer, words):
    services.answer = answer
    url = services.url + {"discord": "/api/webhooks/1/secret", "ntfy": "/vault", "unraid": ""}[name]
    r = client.put(f"/api/alerts/{name}", json={"url": url, "secret": "topsecret"})
    assert r.status_code == 422 and words in r.json()["detail"]
    assert "secret" not in r.text
    assert client.get("/api/alerts").json()["channels"] == {}


def test_finished_and_failed_downloads_are_announced(client, wait, fake, ntfy, monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_URL", "https://models.example.com")
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    message = ntfy.wait(1)[0][1]
    assert message["title"] == "Tiny-GGUF Q4_K_M is ready" and message["message"].endswith(f"saved in {REPO}.")
    assert message["click"] == "https://models.example.com/library" and message["priority"] == 3

    fake.corrupt = True
    (job,) = add(client, "Tiny-Q8_0.gguf")
    wait(job, "failed")
    message = ntfy.wait(2)[1][1]
    assert message["title"] == "Tiny-GGUF Q8_0 did not download" and "checksum" in message["message"]
    assert message["priority"] == 4


def test_pause_and_cancel_are_not_announced(client, wait, fake, ntfy):
    fake.delay.clear()
    (job,) = add(client, "Tiny-Q8_0.gguf")
    wait(job, "downloading")
    client.post(f"/api/downloads/{job}/pause")
    client.post(f"/api/downloads/{job}/cancel")
    fake.delay.set()
    assert ntfy.quiet() and not ntfy.got


def test_switched_off_events_stay_quiet(client, wait, ntfy):
    client.put("/api/alerts", json={"finished": False})
    assert client.get("/api/alerts").json()["events"] == {"finished": False, "failed": True, "updates": True}
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    assert ntfy.quiet() and not ntfy.got


def test_undelivered_alert_is_shown_and_tried_again(client, ntfy, monkeypatch):
    monkeypatch.setattr(alerts, "RETRY_AFTER", (0.3, 0.3))
    ntfy.answer = (503, {}, {})
    alerts.download_failed({"repo": REPO, "label": "Q4_K_M"}, "No network.")
    ntfy.wait(1)
    time.sleep(0.1)
    assert "503" in client.get("/api/alerts").json()["channels"]["ntfy"]["error"]["message"]
    ntfy.answer = None
    ntfy.wait(2)
    time.sleep(0.1)
    assert client.get("/api/alerts").json()["channels"]["ntfy"]["error"] is None
    assert ntfy.quiet() and len(ntfy.got) == 2


def test_refused_alert_is_not_repeated(client, ntfy, monkeypatch):
    monkeypatch.setattr(alerts, "RETRY_AFTER", (0,))
    ntfy.answer = (403, {}, {})
    alerts.download_failed({"repo": REPO, "label": "Q4_K_M"}, "No network.")
    ntfy.wait(1)
    assert ntfy.quiet()


def test_discord_shows_names_as_they_are(client, services):
    client.put("/api/alerts/discord", json={"url": services.url + "/api/webhooks/1/x"})
    alerts.download_failed({"repo": "A/My_Model_1", "label": "Q4_K_M"}, "x")
    assert services.wait(2)[1][1]["embeds"][0]["title"] == r"My\_Model\_1 Q4\_K\_M did not download"


# Newer versions


def replace_upstream(fake, name="Tiny-Q4_K_M.gguf", end=b"new"):
    fake.repos[REPO][name] = fake.repos[REPO][name][: -len(end)] + end
    hub.clear_cache()


@pytest.fixture
def owned(client, wait):
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")


def test_each_new_version_is_announced_once(client, owned, fake, ntfy, wait):
    watch.scheduled_check()
    assert ntfy.quiet() and not ntfy.got
    replace_upstream(fake)
    watch.scheduled_check()
    message = ntfy.wait(1)[0][1]
    assert message["title"] == "A model has a newer version" and message["message"].startswith("Tiny-GGUF Q4_K_M.")
    watch.scheduled_check()
    assert ntfy.quiet() and len(ntfy.got) == 1
    replace_upstream(fake, end=b"newer")
    watch.scheduled_check()
    ntfy.wait(2)

    latest = client.get("/api/library/updates/latest").json()
    assert [u["key"] for u in latest["updates"]] == [KEY] and latest["checked_at"]
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    assert client.get("/api/library/updates/latest").json()["updates"] == []


def test_updates_found_before_alerts_were_set_up_are_announced_later(client, owned, fake, services):
    replace_upstream(fake)
    watch.scheduled_check()
    client.put("/api/alerts/ntfy", json={"url": services.url + "/vault"})
    services.got.clear()
    watch.scheduled_check()
    services.wait(1)


def test_one_unreadable_repository_does_not_stop_the_check(client, owned, fake, ntfy, wait, monkeypatch):
    (job,) = add(client, "thing-q5_k_m.gguf", repo="Other/Thing-GGUF")
    wait(job, "completed")
    ntfy.wait(1)
    ntfy.got.clear()
    replace_upstream(fake)
    real = hub.model

    def flaky(repo, *a):
        if repo.startswith("Other/"):
            raise HTTPException(502, "Hugging Face answered with an error (500).")
        return real(repo, *a)

    monkeypatch.setattr(library.hub, "model", flaky)
    watch.scheduled_check()
    ntfy.wait(1)
    assert "500" in watch.status()["error"]["message"]
    assert client.get("/api/library/updates").status_code == 502  # the button still says so


def test_schedule(client, monkeypatch):
    now = time.time()
    assert watch.due(now)
    watch.scheduled_check()
    assert not watch.due(now + 86000) and watch.due(now + 86500)
    client.put("/api/alerts", json={"check_every": "week"})
    assert not watch.due(now + 86500) and watch.due(now + 7 * 86500)
    client.put("/api/alerts", json={"check_every": "never"})
    assert not watch.due(now + 10**9)
    assert client.get("/api/alerts").json()["check"]["every"] == "never"
    client.put("/api/alerts", json={"check_every": "day"})

    def offline(*_):
        raise HTTPException(502, "Could not reach Hugging Face.")

    monkeypatch.setattr(library, "updates", offline)
    watch.scheduled_check()
    assert not watch.due(now + 3000) and watch.due(now + 3700)
    assert "reach" in client.get("/api/alerts").json()["check"]["error"]["message"]


def test_alert_settings_survive_other_settings(client, ntfy):
    client.put("/api/settings", json={"max_active": 3})
    assert db.get_settings()["max_active"] == 3 and "alerts" not in db.get_settings()
    assert "ntfy" in client.get("/api/alerts").json()["channels"]
