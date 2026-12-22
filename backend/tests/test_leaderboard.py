import json
import time

from fastapi import HTTPException

from app import config, leaderboard

from .test_scores import entry, ranked  # noqa: F401


def board(client):
    end = time.time() + 5
    while (r := client.get("/api/leaderboard").json())["unchecked"] and time.time() < end:
        time.sleep(0.02)
    assert not r["unchecked"] and not r["checking"]
    return r


def lookups(fake):
    return [r for r in fake.requests if r[1] == "/api/models"]


def test_off_without_a_key(client, ranked):  # noqa: F811
    r = client.get("/api/leaderboard").json()
    assert (r["enabled"], r["models"], r["unchecked"]) == (False, [], 0)
    assert not lookups(ranked)


def test_ranked_list_with_links(client, ranked):  # noqa: F811
    ranked.repos["Acme/Tiny-8B-GGUF"] = ranked.repos.pop("Acme/Tiny-GGUF")
    ranked.extra["Acme/Tiny-8B-GGUF"] = ranked.extra.pop("Acme/Tiny-GGUF")
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    models = board(client)["models"]
    assert [(m["name"], m["rank"], m["score"], m["repo"]) for m in models] == [
        ("Closed 1", 1, 70, None),
        ("Mini 9B", 2, 40, "Other/Mini-9B-GGUF"),
        ("Tiny 8B", 3, 30.6, "Acme/Tiny-8B-GGUF"),
    ]
    assert models[2]["setting"] == "High" and models[2]["others"] == [{"setting": "Low", "score": 20.2}]
    assert models[2]["logo_org"] == "qwen"
    sizes = {n: len(d) for n, d in ranked.repos["Acme/Tiny-8B-GGUF"].items()}
    assert models[2]["quants"] == [  # not the 16-bit one
        {"quant": "Q4_K_M", "bits": 4, "size": sizes["Tiny-Q4_K_M.gguf"]},
        {"quant": "Q8_0", "bits": 8, "size": sizes["Tiny-Q8_0.gguf"]},
    ]
    assert models[2]["projector"] == sizes["mmproj-F16.gguf"] and models[0]["quants"] == []

    # The answers are remembered, and only the ones that got old are asked for again.
    n = len(lookups(ranked))
    board(client)
    assert len(lookups(ranked)) == n
    file = config.DATA_DIR / "leaderboard.json"
    known = json.loads(file.read_text())
    for e in known.values():
        e["at"] -= 2 * 86400
    file.write_text(json.dumps(known))
    client.get("/api/leaderboard")
    end = time.time() + 5
    while leaderboard._scan_lock.locked() and time.time() < end:
        time.sleep(0.02)
    assert len(lookups(ranked)) == n + 1  # the model without a repository


def test_sizes_are_added_to_older_answers(client, ranked):  # noqa: F811
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    old = {"google/9b mini": {"repo": "Other/Mini-9B-GGUF", "at": time.time()}}
    (config.DATA_DIR / "leaderboard.json").write_text(json.dumps(old))
    assert board(client)["models"][1]["quants"][0]["quant"] == "Q4_0"


def test_no_link_when_the_top_score_is_another_repositorys(client, ranked):  # noqa: F811
    ranked.aa_models = [entry("Duo 8B (Reasoning)", "Alibaba", 50), entry("Duo 8B Instruct", "Alibaba", 20)]
    ranked.repos["x/Duo-8B-Instruct-GGUF"] = {}
    ranked.extra["x/Duo-8B-Instruct-GGUF"] = {"tags": ["base_model:quantized:Qwen/Duo-8B-Instruct"]}
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    (duo,) = board(client)["models"]
    assert (duo["score"], duo["repo"]) == (50, None)


def test_waits_after_hugging_face_refuses(client, ranked, monkeypatch):  # noqa: F811
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise HTTPException(429, "Slow down.")

    monkeypatch.setattr(leaderboard.scores, "top_repo", refuse)
    client.get("/api/leaderboard")
    end = time.time() + 5
    while (r := client.get("/api/leaderboard").json())["checking"] and time.time() < end:
        time.sleep(0.02)
    n = len(calls)
    assert n and (r["checking"], r["unchecked"], len(r["models"])) == (False, 3, 3)
    client.get("/api/leaderboard")
    assert len(calls) == n


def test_chart_is_saved_next_to_other_preferences(client):
    chart = {"base": "open", "fits": "gpu", "added": ["openai/9 gpt"], "removed": ["alibaba/8b tiny"]}
    assert client.put("/api/auth/chart", json=chart).status_code == 200
    client.put("/api/auth/prefs", json={"vram_gb": 24, "ram_gb": 64})
    prefs = lambda: client.get("/api/auth/state").json()["user"]["prefs"]  # noqa: E731
    assert prefs() == {"vram_gb": 24, "ram_gb": 64, "chart": chart}
    client.put("/api/auth/chart", json={"base": "none"})
    assert prefs() == {"vram_gb": 24, "ram_gb": 64, "chart": {"base": "none", "fits": "any", "added": [], "removed": []}}
    assert client.put("/api/auth/chart", json={"base": "all"}).status_code == 422
