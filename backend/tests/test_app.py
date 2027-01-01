import hashlib
import time

import pytest
from fastapi.testclient import TestClient

from app import config, db, downloader, hub, library, main

from .fake_hub import gguf

REPO = "Acme/Tiny-GGUF"


def add(client, *variants, repo=REPO, **extra):
    r = client.post("/api/downloads", json={"repo": repo, "variants": list(variants), **extra})
    assert r.status_code == 200, r.text
    return r.json()["ids"]


def on_disk():
    return sorted(str(p.relative_to(config.MODELS_DIR)) for p in config.MODELS_DIR.rglob("*") if p.is_file())


# Accounts


def test_everything_needs_a_login(client):
    anon = TestClient(main.app, headers={"X-ModelVault": "1"})
    for route in main.app.routes:
        for method in getattr(route, "methods", ()):
            path = route.path
            if not path.startswith("/api/") or path.startswith(("/api/auth/", "/api/public/", "/api/health", "/api/{rest")):
                continue
            url = path.format(owner="a", name="b", job_id=1, action="pause", share_id=1, user_id=1, key_id=1)
            assert anon.request(method, url, json={}).status_code == 401, (method, path)


def test_setup_only_works_once(client):
    assert client.post("/api/auth/setup", json={"username": "x", "password": "longenough"}).status_code == 409


def test_login_and_rate_limit(client):
    anon = TestClient(main.app, headers={"X-ModelVault": "1"})
    good = {"username": "HARI", "password": "correct horse"}
    assert anon.post("/api/auth/login", json=good).status_code == 200
    assert anon.get("/api/auth/state").json()["user"]["username"] == "hari"
    anon.post("/api/auth/logout")
    assert anon.get("/api/library").status_code == 401
    for _ in range(8):
        assert anon.post("/api/auth/login", json={**good, "password": "nope"}).status_code == 401
    assert anon.post("/api/auth/login", json=good).status_code == 429


def test_changes_need_the_custom_header(client):
    r = client.post("/api/auth/logout", headers={"X-ModelVault": ""})
    assert r.status_code == 200  # present but empty still proves a same-origin script sent it
    bare = TestClient(main.app)
    assert bare.post("/api/auth/login", json={"username": "hari", "password": "correct horse"}).status_code == 403


def test_member_cannot_administer(client):
    client.post("/api/users", json={"username": "guest", "password": "longenough"})
    guest = TestClient(main.app, headers={"X-ModelVault": "1"})
    guest.post("/api/auth/login", json={"username": "guest", "password": "longenough"})
    assert guest.get("/api/library").status_code == 200
    assert guest.get("/api/settings").status_code == 403
    assert guest.get("/api/users").status_code == 403
    assert guest.post("/api/library/delete", json={"keys": ["x"]}).status_code == 403


def test_password_change_signs_out_other_devices(client):
    other = TestClient(main.app, headers={"X-ModelVault": "1"})
    other.post("/api/auth/login", json={"username": "hari", "password": "correct horse"})
    assert client.post("/api/auth/password", json={"current": "wrong", "new": "another one"}).status_code == 403
    assert client.post("/api/auth/password", json={"current": "correct horse", "new": "another one"}).status_code == 200
    assert client.get("/api/library").status_code == 200
    assert other.get("/api/library").status_code == 401


# Hugging Face


def test_search_and_paging(client):
    first = client.get("/api/hub/search").json()
    assert first["models"][0]["id"] == REPO and first["cursor"] == "two"
    assert first["models"][0]["logo_org"] == "Base"
    second = client.get("/api/hub/search", params={"cursor": "two"}).json()
    assert second["models"][0]["id"] == "Other/Thing-GGUF" and second["cursor"] is None


def test_model_details(client):
    m = client.get(f"/api/hub/models/{REPO}").json()
    assert [v["quant"] for v in m["variants"]] == ["Q4_K_M", "Q8_0", "BF16"]
    assert m["default_companions"] == ["mmproj-F16.gguf"]
    assert m["license"] == "mit" and m["base_model"] == "Base/Tiny"
    assert client.get(f"/api/hub/models/{REPO}/readme").json()["markdown"].strip() == "# Hello"
    assert client.get("/api/hub/models/No/Such").status_code == 404


def test_quantizations_of_base_model(client):
    assert [m["id"] for m in client.get("/api/hub/models/Base/Tiny/quantizations").json()] == [REPO]


def test_logo(client, fake):
    r = client.get("/api/hub/logo/Base")
    assert r.headers["content-type"] == "image/png" and "sandbox" in r.headers["content-security-policy"]
    before = len(fake.requests)
    assert client.get("/api/hub/logo/Base").status_code == 200
    assert len(fake.requests) == before  # second time from disk
    assert client.get("/api/hub/logo/Nobody").status_code == 404


def test_token_is_checked_and_never_returned(client):
    assert client.put("/api/settings", json={"hf_token": "hf_bad"}).status_code == 422
    assert client.put("/api/settings", json={"hf_token": "hf_good"}).json()["account"] == "tester"
    r = client.get("/api/settings")
    assert r.json()["hf_token_source"] == "settings" and "hf_good" not in r.text


# Downloads


def test_download_brings_every_shard_and_the_projector(client, wait, fake):
    (job,) = add(client, "BF16/Tiny-BF16.gguf")
    done = wait(job, "completed", "failed")
    assert done["status"] == "completed", done["error"]
    assert on_disk() == [
        f"{REPO}/BF16/Tiny-BF16-00001-of-00002.gguf", f"{REPO}/BF16/Tiny-BF16-00002-of-00002.gguf", f"{REPO}/mmproj-F16.gguf",
    ]
    for name, data in fake.repos[REPO].items():
        path = config.MODELS_DIR / REPO / name
        if path.exists():
            assert path.read_bytes() == data
            assert path.stat().st_mode & 0o444 == 0o444
    (item,) = client.get("/api/library").json()
    assert item["complete"] and item["quant"] == "BF16" and item["companions"][0]["kind"] == "vision"
    assert item["info"]["context_length"] == 4096 and item["info"]["params"] == 2_000_000


def test_shared_projector_is_fetched_once(client, wait, fake):
    for job in add(client, "Tiny-Q4_K_M.gguf", "Tiny-Q8_0.gguf"):
        assert wait(job, "completed", "failed")["status"] == "completed"
    heads = [p for m, p, _ in fake.requests if m == "HEAD" and p.endswith("mmproj-F16.gguf")]
    assert len(heads) == 1


def test_token_stays_with_hugging_face(client, wait, fake):
    fake.extra["Other/Thing-GGUF"] = {"gated": "auto"}
    (job,) = add(client, "thing-q5_k_m.gguf", repo="Other/Thing-GGUF")
    failed = wait(job, "failed")
    assert "terms" in failed["error"]
    client.put("/api/settings", json={"hf_token": "hf_good"})
    client.post(f"/api/downloads/{job}/resume")
    wait(job, "completed")
    cdn = [h for _, p, h in fake.requests if p.startswith("/cdn/")]
    assert cdn and not any("authorization" in h for h in cdn)


def test_pause_keeps_progress_and_resume_continues(client, wait, fake):
    fake.fail_after = None
    db.set_setting("connections", 1)
    real, seen = downloader.Partial.mark, []

    def mark(self, i):
        real(self, i)
        seen.append(i)
        if len(seen) == 3:
            fake.delay.clear()  # the network stalls after three chunks

    downloader.Partial.mark = mark
    try:
        (job,) = add(client, "Tiny-Q8_0.gguf")
        while len(seen) < 3:
            time.sleep(0.01)
        client.post(f"/api/downloads/{job}/pause")
        fake.delay.set()
        while job in downloader.manager.tasks:
            time.sleep(0.01)
        paused = wait(job, "paused")
        assert paused["done_bytes"] >= 3 * downloader.CHUNK
        assert not any(p.endswith("Q8_0.gguf") for p in on_disk())
        fake.requests.clear()
        client.post(f"/api/downloads/{job}/resume")
        wait(job, "completed")
    finally:
        downloader.Partial.mark = real
    ranges = [h["range"] for _, p, h in fake.requests if p.startswith("/cdn/") and p.endswith("Q8_0.gguf")]
    assert "bytes=0-65535" not in ranges
    path = config.MODELS_DIR / REPO / "Tiny-Q8_0.gguf"
    assert path.read_bytes() == fake.repos[REPO]["Tiny-Q8_0.gguf"]


def test_dropped_connections_are_retried(client, wait, fake, monkeypatch):
    fake.fail_after = 200_000
    real = downloader.threading.Event.wait
    monkeypatch.setattr(downloader.threading.Event, "wait", lambda self, t=None: real(self, min(t, 0.05) if t else t))
    (job,) = add(client, "Tiny-Q8_0.gguf")
    while fake.fail_after > 0:
        time.sleep(0.01)
    fake.fail_after = None
    assert wait(job, "completed", "failed")["status"] == "completed"


def test_corrupt_download_never_reaches_the_library(client, wait, fake):
    fake.corrupt = True
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    assert "checksum" in wait(job, "failed")["error"]
    assert client.get("/api/library").json() == []
    fake.corrupt = False
    client.post(f"/api/downloads/{job}/resume")
    wait(job, "completed")


def test_file_is_checked_while_it_downloads(client, wait, fake):
    db.set_setting("connections", 1)
    fake.fail_after = None
    real, seen = downloader.Partial.mark, []

    def mark(self, i):
        real(self, i)
        seen.append(i)
        if len(seen) == 3:
            fake.delay.clear()

    downloader.Partial.mark = mark
    try:
        (job,) = add(client, "Tiny-Q8_0.gguf")
        end = time.time() + 10
        while not (task := downloader.manager.tasks.get(job)) or task.checked < 3 * downloader.CHUNK:
            assert time.time() < end
            time.sleep(0.01)
        assert wait(job, "downloading")
        fake.delay.set()
        wait(job, "completed")
    finally:
        downloader.Partial.mark = real


def test_cancel_removes_the_partial_file(client, wait, fake):
    fake.delay.clear()
    (job,) = add(client, "Tiny-Q8_0.gguf")
    wait(job, "downloading")
    client.post(f"/api/downloads/{job}/cancel")
    fake.delay.set()
    while job in downloader.manager.tasks:
        time.sleep(0.01)
    assert on_disk() == []
    assert client.delete(f"/api/downloads/{job}").status_code == 200


def test_duplicate_and_full_disk_are_refused(client, fake, monkeypatch):
    fake.delay.clear()
    add(client, "Tiny-Q8_0.gguf")
    r = client.post("/api/downloads", json={"repo": REPO, "variants": ["Tiny-Q8_0.gguf"]})
    assert r.status_code == 409 and "queue" in r.json()["detail"]
    monkeypatch.setattr(downloader, "RESERVE", 1 << 60)
    r = client.post("/api/downloads", json={"repo": REPO, "variants": ["Tiny-Q4_K_M.gguf"]})
    assert r.status_code == 409 and "space" in r.json()["detail"]


def test_restart_continues_the_queue(client, wait):
    downloader.manager.shutdown()
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    db.run("UPDATE jobs SET status = 'downloading' WHERE id = ?", (job,))
    downloader.manager.start()
    wait(job, "completed")


def due(job):
    """Let the start time of a scheduled download arrive."""
    db.run("UPDATE jobs SET start_at = ? WHERE id = ?", (time.time() - 1, job))
    downloader.manager.wake.set()


def test_scheduled_download_waits_for_its_time(client, wait, fake):
    at = time.time() + 3600
    (job,) = add(client, "Tiny-Q8_0.gguf", start_at=at)
    (now,) = add(client, "Tiny-Q4_K_M.gguf")  # a waiting download does not hold up the others
    wait(now, "completed")
    held = wait(job, "queued")
    assert held["start_at"] == at and job not in downloader.manager.tasks
    r = client.post("/api/downloads", json={"repo": REPO, "variants": ["Tiny-Q8_0.gguf"]})
    assert r.status_code == 409

    downloader.manager.shutdown()  # the time also survives a restart
    downloader.manager.start()
    time.sleep(0.2)
    assert wait(job, "queued")["start_at"] == at
    due(job)
    assert wait(job, "completed")["start_at"] is None


def test_scheduled_download_can_start_now(client, wait):
    (job,) = add(client, "Tiny-Q8_0.gguf", start_at=time.time() + 3600)
    client.post(f"/api/downloads/{job}/resume")
    wait(job, "completed")
    assert client.post(f"/api/downloads/{job}/schedule", json={"start_at": time.time() + 60}).status_code == 409


def test_running_download_can_move_to_later(client, wait, fake):
    fake.delay.clear()
    (job,) = add(client, "Tiny-Q8_0.gguf")
    wait(job, "downloading")
    at = time.time() + 3600
    assert client.post(f"/api/downloads/{job}/schedule", json={"start_at": at}).status_code == 200
    fake.delay.set()
    while job in downloader.manager.tasks:
        time.sleep(0.01)
    time.sleep(0.2)
    assert wait(job, "queued")["start_at"] == at and job not in downloader.manager.tasks
    due(job)
    wait(job, "completed")


def test_start_time_is_checked(client):
    for bad in (time.time() * 1000, -5):  # milliseconds by mistake
        r = client.post("/api/downloads", json={"repo": REPO, "variants": ["Tiny-Q8_0.gguf"], "start_at": bad})
        assert r.status_code == 422
    assert client.get("/api/downloads").json() == []


def test_database_from_an_older_version_gets_start_times(client, wait):
    db.run("ALTER TABLE jobs DROP COLUMN start_at")
    db.init()
    db.init()
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")


# A table that every quant needs as its second part

SPLIT = "Acme/Split-GGUF"


@pytest.fixture
def split(fake):
    fake.repos[SPLIT] = {
        "Split-IQ3_S-00001-of-00002.gguf": gguf(200_000, seed=11),
        "Split-Q4_K_S-00001-of-00002.gguf": gguf(250_000, seed=12),
        "ngram/Split-ngram-BF16.gguf": gguf(600_000, seed=13),
        "ngram/Split-ngram-Q8_0.gguf": gguf(300_000, seed=14),
        "mmproj-Split-BF16.gguf": gguf(50_000, seed=15),
    }
    return fake.repos[SPLIT]


def part2(quant):
    return config.MODELS_DIR / SPLIT / f"Split-{quant}-00002-of-00002.gguf"


def table_fetches(fake):
    return [p for m, p, _ in fake.requests if m == "HEAD" and "/ngram/" in p]


def test_shared_table_becomes_the_missing_part(client, wait, fake, split):
    m = client.get(f"/api/hub/models/{SPLIT}").json()
    assert [(v["quant"], v["complete"]) for v in m["variants"]] == [("IQ3_S", True), ("Q4_K_S", True)]
    assert m["default_companions"] == ["mmproj-Split-BF16.gguf", "ngram/Split-ngram-BF16.gguf"]
    for job in add(client, "Split-IQ3_S.gguf", "Split-Q4_K_S.gguf", repo=SPLIT):
        done = wait(job, "completed", "failed")
        assert done["status"] == "completed", done["error"]
    assert on_disk() == [
        f"{SPLIT}/Split-IQ3_S-00001-of-00002.gguf", f"{SPLIT}/Split-IQ3_S-00002-of-00002.gguf",
        f"{SPLIT}/Split-Q4_K_S-00001-of-00002.gguf", f"{SPLIT}/Split-Q4_K_S-00002-of-00002.gguf", f"{SPLIT}/mmproj-Split-BF16.gguf",
    ]
    table = split["ngram/Split-ngram-BF16.gguf"]
    assert part2("IQ3_S").read_bytes() == part2("Q4_K_S").read_bytes() == table
    assert part2("IQ3_S").samefile(part2("Q4_K_S")) and len(table_fetches(fake)) == 1
    items = client.get("/api/library").json()
    assert all(i["complete"] and i["frees"] == i["size"] - len(table) for i in items)
    assert client.get("/api/storage").json()["models"] == sum(map(len, split.values())) - len(split["ngram/Split-ngram-Q8_0.gguf"])
    assert client.get("/api/library/updates").json() == []

    client.post("/api/library/delete", json={"keys": [f"{SPLIT}/Split-IQ3_S.gguf"]})
    assert part2("Q4_K_S").read_bytes() == table
    (left,) = client.get("/api/library").json()
    assert left["complete"] and left["frees"] == left["size"]


def test_choosing_the_smaller_table_survives_an_update(client, wait, fake, split):
    small = "ngram/Split-ngram-Q8_0.gguf"
    (job,) = add(client, "Split-IQ3_S.gguf", repo=SPLIT, companions=[small])
    wait(job, "completed")
    assert part2("IQ3_S").read_bytes() == split[small]
    split[small] = split[small][:-3] + b"new"
    hub.clear_cache()
    (update,) = client.get("/api/library/updates").json()
    assert update["remote_key"] == "Split-IQ3_S.gguf" and small in update["companions"]
    (job,) = add(client, update["remote_key"], repo=SPLIT, companions=update["companions"])
    wait(job, "completed")
    assert part2("IQ3_S").read_bytes() == split[small]


def test_switching_tables_leaves_other_quants_alone(client, wait, fake, split):
    for job in add(client, "Split-IQ3_S.gguf", "Split-Q4_K_S.gguf", repo=SPLIT):
        wait(job, "completed")
    (job,) = add(client, "Split-IQ3_S.gguf", repo=SPLIT, companions=["ngram/Split-ngram-Q8_0.gguf"])
    wait(job, "completed")
    assert part2("IQ3_S").read_bytes() == split["ngram/Split-ngram-Q8_0.gguf"]
    assert part2("Q4_K_S").read_bytes() == split["ngram/Split-ngram-BF16.gguf"]


def test_volume_without_hard_links_gets_copies(client, wait, fake, split, monkeypatch):
    def refuse(*_):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(downloader.os, "link", refuse)
    for job in add(client, "Split-IQ3_S.gguf", "Split-Q4_K_S.gguf", repo=SPLIT):
        assert wait(job, "completed", "failed")["status"] == "completed"
    assert part2("IQ3_S").read_bytes() == part2("Q4_K_S").read_bytes()
    assert not part2("IQ3_S").samefile(part2("Q4_K_S"))


def test_space_check_counts_a_shared_table_once(client, fake, split, monkeypatch):
    from collections import namedtuple

    once = sum(map(len, split.values())) - len(split["ngram/Split-ngram-Q8_0.gguf"])
    disk = namedtuple("disk", "total used free")
    body = {"repo": SPLIT, "variants": ["Split-IQ3_S.gguf", "Split-Q4_K_S.gguf"]}
    fake.delay.clear()
    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda _: disk(once, 0, once - 1))
    assert client.post("/api/downloads", json=body).status_code == 409
    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda _: disk(once, 0, once))
    # One at a time, so the second request has to notice what the queue will already bring.
    for v in body["variants"]:
        assert client.post("/api/downloads", json={**body, "variants": [v]}).status_code == 200


# Library


def test_hand_copied_files_show_up_and_delete_keeps_neighbours(client, wait):
    for job in add(client, "Tiny-Q4_K_M.gguf", "Tiny-Q8_0.gguf"):
        wait(job, "completed")
    loose = config.MODELS_DIR / "mine.gguf"
    loose.write_bytes(b"not really")
    items = {i["key"]: i for i in client.get("/api/library").json()}
    assert items["mine.gguf"]["repo"] is None and "error" in items["mine.gguf"]["info"]
    client.post("/api/library/delete", json={"keys": [f"{REPO}/Tiny-Q4_K_M.gguf"]})
    assert on_disk() == [f"{REPO}/Tiny-Q8_0.gguf", f"{REPO}/mmproj-F16.gguf", "mine.gguf"]
    client.post("/api/library/delete", json={"keys": [f"{REPO}/Tiny-Q8_0.gguf"]})
    assert on_disk() == ["mine.gguf"] and not (config.MODELS_DIR / "Acme").exists()


def preview(client, *keys):
    return client.post("/api/library/delete/preview", json={"keys": keys}).json()


def remove(client, *keys):
    return client.post("/api/library/delete", json={"keys": keys})


def used():
    """What the files really take, each inode once."""
    stats = [p.stat() for p in config.MODELS_DIR.rglob("*.gguf")]
    return sum({s.st_ino: s.st_size for s in stats}.values())


def test_shared_table_is_freed_with_the_last_quant(client, wait, fake, split):
    for job in add(client, "Split-IQ3_S.gguf", "Split-Q4_K_S.gguf", repo=SPLIT):
        wait(job, "completed")
    a, b = f"{SPLIT}/Split-IQ3_S.gguf", f"{SPLIT}/Split-Q4_K_S.gguf"
    table, before = len(split["ngram/Split-ngram-BF16.gguf"]), used()
    one = preview(client, a)
    assert one["frees"] == len(split["Split-IQ3_S-00001-of-00002.gguf"]) and one["stays"] == table
    assert preview(client, a, b) == {"frees": before, "stays": 0, "links": 0}  # the projector goes too
    # A name somewhere the library does not look keeps the table on the disk.
    extra = config.MODELS_DIR / ".elsewhere"
    extra.hardlink_to(part2("IQ3_S"))
    assert preview(client, a, b) == {"frees": before - table, "stays": table, "links": 0}
    extra.unlink()
    assert remove(client, a, b).json() == {"deleted": 2, "freed": before, "failed": []}
    assert on_disk() == []


def test_deleting_several_models_at_once(client, wait):
    for job in add(client, "Tiny-Q4_K_M.gguf", "Tiny-Q8_0.gguf"):
        wait(job, "completed")
    for name in ("mine.gguf", "keep.gguf"):
        (config.MODELS_DIR / name).write_bytes(gguf(1000))
    client.post("/api/shares", json={"key": f"{REPO}/Tiny-Q4_K_M.gguf"})
    keys, before = [f"{REPO}/Tiny-Q4_K_M.gguf", "mine.gguf", "mine.gguf"], used()
    plan = preview(client, *keys)
    assert plan["links"] == 1 and len(on_disk()) == 5
    assert remove(client, *keys).json() == {"deleted": 2, "freed": plan["frees"], "failed": []}
    assert before - used() == plan["frees"]
    assert on_disk() == [f"{REPO}/Tiny-Q8_0.gguf", f"{REPO}/mmproj-F16.gguf", "keep.gguf"]


def test_one_bad_choice_deletes_nothing(client, wait, fake):
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    (config.MODELS_DIR / "mine.gguf").write_bytes(gguf(1000))
    before = on_disk()
    assert remove(client, "mine.gguf", "gone.gguf").status_code == 404
    assert remove(client).status_code == 422
    fake.repos[REPO]["Tiny-Q4_K_M.gguf"] = gguf(300_000, seed=99)
    hub.clear_cache()
    fake.delay.clear()
    add(client, "Tiny-Q4_K_M.gguf")  # an update that is on its way
    r = remove(client, "mine.gguf", f"{REPO}/Tiny-Q4_K_M.gguf")
    assert r.status_code == 409 and "Tiny-Q4_K_M" in r.json()["detail"]
    assert [p for p in on_disk() if ".modelvault" not in p] == before


def test_a_model_the_nas_refuses_does_not_stop_the_others(client, wait, monkeypatch):
    for job in add(client, "Tiny-Q4_K_M.gguf", "Tiny-Q8_0.gguf"):
        wait(job, "completed")
    (config.MODELS_DIR / "mine.gguf").write_bytes(gguf(1000))
    real = library._remove

    def refuse(rel):
        if "Q8_0" in rel:
            raise PermissionError(13, "Permission denied")
        real(rel)

    monkeypatch.setattr(library, "_remove", refuse)
    before = used()
    r = remove(client, f"{REPO}/Tiny-Q4_K_M.gguf", f"{REPO}/Tiny-Q8_0.gguf", "mine.gguf").json()
    assert r["deleted"] == 2 and r["freed"] == before - used()
    assert [f["name"] for f in r["failed"]] == ["Tiny-Q8_0"] and "PUID" in r["failed"][0]["error"]
    assert on_disk() == [f"{REPO}/Tiny-Q8_0.gguf", f"{REPO}/mmproj-F16.gguf"]  # it still needs the projector


@pytest.mark.parametrize("key", ["../data/modelvault.db", "/etc/passwd", ".modelvault/partial", ""])
def test_delete_cannot_leave_the_volume(client, key):
    assert client.post("/api/library/delete", json={"keys": [key]}).status_code == 404
    assert (config.DATA_DIR / "modelvault.db").exists()


def test_download_to_this_device(client, wait, fake):
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    r = client.get("/api/library/file", params={"path": f"{REPO}/Tiny-Q4_K_M.gguf"})
    assert r.content == fake.repos[REPO]["Tiny-Q4_K_M.gguf"]
    assert client.get("/api/library/file", params={"path": "../data/modelvault.db"}).status_code == 404


def test_integrity_check(client, wait):
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    key = f"{REPO}/Tiny-Q4_K_M.gguf"

    def check():
        client.post("/api/library/check", json={"key": key})
        while (state := client.get("/api/library").json()[0]["check"])["status"] == "running":
            time.sleep(0.01)
        return state

    assert check()["status"] == "ok"
    with open(config.MODELS_DIR / key, "r+b") as f:
        f.seek(5000)
        f.write(b"rot")
    assert check()["bad"] == [key]


def test_update_available(client, wait, fake):
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    assert client.get("/api/library/updates").json() == []
    fresh = fake.repos[REPO]["Tiny-Q4_K_M.gguf"][:-3] + b"new"
    fake.repos[REPO]["Tiny-Q4_K_M.gguf"] = fresh
    hub.clear_cache()
    (update,) = client.get("/api/library/updates").json()
    (job,) = add(client, update["remote_key"])
    wait(job, "completed")
    assert (config.MODELS_DIR / REPO / "Tiny-Q4_K_M.gguf").read_bytes() == fresh
    assert client.get("/api/library/updates").json() == []


# Shares


@pytest.fixture
def model(client, wait):
    (job,) = add(client, "Tiny-Q4_K_M.gguf")
    wait(job, "completed")
    return f"{REPO}/Tiny-Q4_K_M.gguf"


def test_share_link(client, model, fake):
    s = client.post("/api/shares", json={"key": model}).json()
    anon = TestClient(main.app)
    page = anon.get(f"/api/public/shares/{s['token']}").json()
    assert [f["name"] for f in page["files"]] == ["Tiny-Q4_K_M.gguf", "mmproj-F16.gguf"]
    assert anon.get(f"/api/public/shares/{s['token']}/logo").status_code == 200
    url, data = f"/s/{s['token']}/{model}", fake.repos[REPO]["Tiny-Q4_K_M.gguf"]
    r = anon.get(url)
    assert hashlib.sha256(r.content).digest() == hashlib.sha256(data).digest()
    assert 'filename="Tiny-Q4_K_M.gguf"' in r.headers["content-disposition"]
    r = anon.get(url, headers={"Range": "bytes=1000-1999"})
    assert r.status_code == 206 and r.content == data[1000:2000]
    assert client.get("/api/shares").json()[0]["downloads"] == 1
    assert anon.get(f"/s/{s['token']}/{REPO}/Tiny-Q8_0.gguf").status_code == 404
    assert anon.get(f"/s/{s['token']}/..%2f..%2fdata%2fmodelvault.db").status_code == 404
    client.delete(f"/api/shares/{s['id']}")
    assert anon.get(url).status_code == 404


def test_share_password(client, model):
    s = client.post("/api/shares", json={"key": model, "password": "sesame"}).json()
    anon = TestClient(main.app, headers={"X-ModelVault": "1"})
    base, url = f"/api/public/shares/{s['token']}", f"/s/{s['token']}/{model}"
    assert "files" not in anon.get(base).json()
    assert anon.get(url).status_code == 401
    assert anon.get(url, auth=("", "wrong")).status_code == 401
    assert anon.get(url, auth=("", "sesame")).status_code == 200
    assert anon.post(f"{base}/unlock", json={"password": "wrong"}).status_code == 403
    assert anon.post(f"{base}/unlock", json={"password": "sesame"}).status_code == 200
    assert anon.get(url).status_code == 200


def test_share_expires(client, model):
    s = client.post("/api/shares", json={"key": model, "days": 1}).json()
    db.run("UPDATE shares SET expires_at = ?", (time.time() - 1,))
    assert TestClient(main.app).get(f"/api/public/shares/{s['token']}").status_code == 404
