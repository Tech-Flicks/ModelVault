import os
import time

import pytest

from .fake_hub import FakeHub, gguf

HUB = FakeHub()
# huggingface_hub reads these once, on import.
os.environ["HF_ENDPOINT"] = HUB.url
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["AA_ENDPOINT"] = HUB.url + "/aa"
for name in ("HF_TOKEN", "AA_API_KEY", "HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(name, None)

from fastapi.testclient import TestClient  # noqa: E402

from app import auth, config, downloader, hub, leaderboard, library, main, scores, shares  # noqa: E402

PASSWORD = "correct horse"


@pytest.fixture
def fake():
    HUB.repos = {
        "Acme/Tiny-GGUF": {
            "Tiny-Q4_K_M.gguf": gguf(300_000, seed=1),
            "Tiny-Q8_0.gguf": gguf(700_000, seed=2),
            "BF16/Tiny-BF16-00001-of-00002.gguf": gguf(500_000, seed=3),
            "BF16/Tiny-BF16-00002-of-00002.gguf": gguf(200_000, seed=4),
            "mmproj-F16.gguf": gguf(90_000, seed=5),
            "mmproj-F32.gguf": gguf(180_000, seed=6),
        },
        "Other/Thing-GGUF": {"thing-q5_k_m.gguf": gguf(100_000, seed=7)},
    }
    HUB.extra = {"Acme/Tiny-GGUF": {"tags": ["base_model:Base/Tiny", "base_model:quantized:Base/Tiny"]}}
    HUB.fail_after, HUB.corrupt = None, False
    HUB.aa_models = []
    HUB.requests.clear()
    HUB.delay.set()
    yield HUB
    HUB.delay.set()


@pytest.fixture
def client(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "PARTIAL_DIR", tmp_path / "models/.modelvault/partial")
    monkeypatch.setattr(downloader, "CHUNK", 64 * 1024)
    monkeypatch.setattr(downloader, "RESERVE", 0)
    config.MODELS_DIR.mkdir()
    hub.clear_cache()
    monkeypatch.setattr(scores, "_failed", None)
    monkeypatch.setattr(leaderboard, "_retry_at", 0)
    monkeypatch.setattr(leaderboard, "PAUSE", 0)
    library.checks.clear()
    auth.login_limit.failures.clear()
    shares.unlock_limit.failures.clear()
    with TestClient(main.app, headers={"X-ModelVault": "1"}) as c:
        assert c.post("/api/auth/setup", json={"username": "hari", "password": PASSWORD}).status_code == 200
        yield c
        fake.delay.set()  # a stalled download would outlive this test and disturb the next one


@pytest.fixture
def wait(client):
    def until(job_id, *statuses, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            job = next(j for j in client.get("/api/downloads").json() if j["id"] == job_id)
            if job["status"] in statuses:
                return job
            time.sleep(0.03)
        raise AssertionError(f"job is still {job['status']}: {job['error']}")

    return until
