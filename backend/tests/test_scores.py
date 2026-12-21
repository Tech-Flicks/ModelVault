import json
import time

import pytest

from app import config, scores

from .fake_hub import gguf


def entry(name, creator, score, **evals):
    return {
        "id": name, "name": name, "slug": name.split(" (")[0].lower().replace(" ", "-"),
        "model_creator": {"name": creator},
        "evaluations": {"artificial_analysis_intelligence_index": score, **evals},
    }


def index(*entries):
    models = [
        {"name": n, "slug": n, "creator": c, "score": s, "coding": None, "agentic": None} for n, c, s in entries
    ]
    return scores._build({"at": 0, "version": 5, "models": models})


LIST = index(
    ("GPT-9", "OpenAI", 60),
    ("Qwen3.5 122B A10B (Reasoning)", "Alibaba", 42),
    ("Qwen3.5 122B A10B (Non-reasoning)", "Alibaba", 36),
    ("Gemma 4 31B (Reasoning)", "Google", 39),
    ("gpt-oss-120b (High)", "OpenAI", 33),
    ("Llama 3.3 Instruct 70B", "Meta", 14),
    ("NVIDIA Nemotron 3 Nano 30B A3B (Reasoning)", "NVIDIA", 24),
    ("DeepSeek V3 (Dec '24)", "DeepSeek", 16),
    ("Qwen3 235B A22B 2507 (Reasoning)", "Alibaba", 30),
    ("Qwen3 235B A22B 2507 Instruct", "Alibaba", 25),
    ("Kimi K2 Thinking", "Kimi", 41),
    ("Kimi K2", "Kimi", 26),
    ("Qwen3 Next 80B A3B (Reasoning)", "Alibaba", 27),
    ("Nanbeige4.3-3B", "Nanbeige", 20),
)


@pytest.mark.parametrize("repo, source, score", [
    ("unsloth/Qwen3.5-122B-A10B-GGUF", "Qwen/Qwen3.5-122B-A10B", 42),
    ("Qwen/Qwen3.5-122B-A10B", None, 42),
    ("bartowski/google_gemma-4-31B-it-GGUF", "google/gemma-4-31B-it", 39),
    ("mradermacher/gpt-oss-120b-i1-GGUF", "openai/gpt-oss-120b", 33),
    ("bartowski/Llama-3.3-70B-Instruct-GGUF", "meta-llama/Llama-3.3-70B-Instruct", 14),
    ("unsloth/Nemotron-3-Nano-30B-A3B-GGUF", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", 24),
    ("x/Nanbeige4.3-3B-Q4_K_M-GGUF", "Nanbeige/Nanbeige4.3-3B", 20),
    # Reasoning and instruct versions that were published as separate models keep their own scores.
    ("unsloth/Qwen3-235B-A22B-Thinking-2507-GGUF", "Qwen/Qwen3-235B-A22B-Thinking-2507", 30),
    ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen/Qwen3-235B-A22B-Instruct-2507", 25),
    ("unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF", "Qwen/Qwen3-Next-80B-A3B-Instruct", None),
    ("unsloth/Kimi-K2-Thinking-GGUF", "moonshotai/Kimi-K2-Thinking", 41),
    ("unsloth/Kimi-K2-Instruct-GGUF", "moonshotai/Kimi-K2-Instruct", 26),
    # Anything uncertain gets nothing.
    ("someone/Qwen3.5-122B-A10B", None, None),
    ("x/Qwen3.5-122B-A10B-abliterated-GGUF", "Qwen/Qwen3.5-122B-A10B", None),
    ("x/Qwen3.5-122B-A10B-REAP-GGUF", "Qwen/Qwen3.5-122B-A10B", None),
    ("x/Qwen3.5-122B-A10B-qat-GGUF", "Qwen/Qwen3.5-122B-A10B", None),
    ("x/Cool-Merge-GGUF", "someone/Cool-Merge", None),
    ("x/Qwen3.5-122B-A10B-Base-GGUF", "Qwen/Qwen3.5-122B-A10B-Base", None),
    ("x/Qwen3.5-12B-GGUF", "Qwen/Qwen3.5-12B", None),
    ("x/DeepSeek-V3-GGUF", "deepseek-ai/DeepSeek-V3", None),
])
def test_matching(repo, source, score):
    found = scores._public(LIST, {"id": repo, "quantized_from": source})
    assert (found and found["score"]) == score


def test_ranks_count_models_and_not_settings():
    ranks = {g["name"]: g["rank"] for g in LIST["ranked"]}
    assert ranks["GPT-9"] == 1 and ranks["Qwen3.5 122B A10B"] == 2 and ranks["Kimi K2 Thinking"] == 3
    tied = index(("A", "X", 9), ("B", "X", 9), ("C", "X", 8))
    assert [g["rank"] for g in tied["ranked"]] == [1, 1, 3]


@pytest.fixture
def ranked(fake):
    fake.extra["Acme/Tiny-GGUF"]["tags"] = ["base_model:Qwen/Tiny-8B", "base_model:quantized:Qwen/Tiny-8B"]
    fake.repos["Other/Mini-9B-GGUF"] = {"mini-q4_0.gguf": gguf(1000)}
    fake.extra["Other/Mini-9B-GGUF"] = {"tags": ["base_model:quantized:google/Mini-9B-it"]}
    fake.aa_models = [
        entry("Closed 1", "Anthropic", 70),
        entry("Tiny 8B (Low)", "Alibaba", 20.2),
        entry("Tiny 8B (High)", "Alibaba", 30.6, artificial_analysis_coding_index=28.1),
        entry("Untested", "Alibaba", None),
        entry("Mini 9B", "Google", 40),
    ]
    return fake


def asked(fake):
    return [r for r in fake.requests if r[1].startswith("/aa/")]


def test_off_without_a_key(client, ranked):
    assert client.get("/api/scores").json()["enabled"] is False
    assert all(m["aa"] is None for m in client.get("/api/hub/search?q=tiny").json()["models"])
    assert client.get("/api/hub/search?sort=score").json() == {"models": [], "cursor": None}
    assert not asked(ranked)


def test_key_turns_scores_on_and_off(client, ranked):
    client.get("/api/hub/search?q=tiny")  # cached without a score
    assert client.put("/api/settings", json={"aa_api_key": "aa_bad"}).status_code == 422
    assert client.get("/api/settings").json()["aa_api_key_source"] is None
    assert client.put("/api/settings", json={"aa_api_key": "aa_good"}).status_code == 200
    r = client.get("/api/settings")
    assert r.json()["aa_api_key_source"] == "settings" and "aa_good" not in r.text
    assert client.get("/api/scores").json()["models"] == 3

    # The repository is called Tiny-GGUF, but its tags name the model it was made from.
    aa = client.get("/api/hub/search?q=tiny").json()["models"][0]["aa"]
    assert (aa["score"], aa["setting"], aa["rank"], aa["ranked"], aa["coding"]) == (30.6, "High", 3, 3, 28.1)
    assert aa["others"] == [{"setting": "Low", "score": 20.2}]
    assert client.get("/api/hub/models/Acme/Tiny-GGUF").json()["aa"]["score"] == 30.6

    client.put("/api/settings", json={"aa_api_key": ""})
    assert client.get("/api/hub/search?q=tiny").json()["models"][0]["aa"] is None
    assert not (config.DATA_DIR / "artificial-analysis.json").exists()


def test_sort_by_score(client, ranked):
    # The walk down the ranking looks repositories up by model name.
    ranked.repos["Acme/Tiny-8B-GGUF"] = ranked.repos.pop("Acme/Tiny-GGUF")
    ranked.extra["Acme/Tiny-8B-GGUF"] = ranked.extra.pop("Acme/Tiny-GGUF")
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    r = client.get("/api/hub/search?sort=score").json()
    assert [m["id"] for m in r["models"]] == ["Other/Mini-9B-GGUF", "Acme/Tiny-8B-GGUF"] and r["cursor"] is None
    r = client.get("/api/hub/search?sort=score&q=gguf").json()
    assert [m["aa"]["score"] for m in r["models"]] == [40, 30.6]  # Thing-GGUF has no score


def test_refreshes_once_a_day_and_keeps_the_old_list(client, ranked):
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    n = len(asked(ranked))
    client.get("/api/hub/search?q=tiny")
    assert len(asked(ranked)) == n

    file = config.DATA_DIR / "artificial-analysis.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "at": time.time() - 90_000}))
    ranked.aa_models = []  # the service has a bad day
    assert client.get("/api/hub/search?q=tiny").json()["models"][0]["aa"]["score"] == 30.6
    end = time.time() + 5
    while not (status := client.get("/api/scores").json())["error"] and time.time() < end:
        time.sleep(0.02)
    assert status["error"] and status["models"] == 3
    n = len(asked(ranked))
    client.get("/api/scores")
    assert len(asked(ranked)) == n  # waits before it tries again
