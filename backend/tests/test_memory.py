import io
import json
import time

import pytest

from app import config, gguf, leaderboard, memory

from .fake_hub import gguf as header
from .test_leaderboard import board
from .test_scores import ranked  # noqa: F401

SMALL = {"block_count": 2, "embedding_length": 256, "attention.head_count": 2, "attention.head_count_kv": 2}
SLIDING = {**SMALL, "attention.sliding_window": 32, "attention.sliding_window_pattern": 2}
COMPRESSED = {
    "block_count": 2, "embedding_length": 128, "attention.head_count": 1, "attention.head_count_kv": 1,
    "attention.key_length": 576, "attention.value_length": 512, "attention.key_length_mla": 192, "attention.value_length_mla": 128,
}
RECURRENT = {"ssm.inner_size": 256, "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 2}
# Tiny models from llama.cpp's own tests, and the size of the cache it made for 2,048 and 32,768 tokens
# with four slots and a shared context (the llama.cpp in llama-cpp-python 0.3.38).
MEASURED = {
    "llama": (SMALL, 4194304, 67108864),
    "gemma3": (SLIDING, 2883584, 34340864),
    "gpt-oss": (SLIDING, 2883584, 34340864),
    "gemma4": ({
        "block_count": 10, "embedding_length": 256, "attention.head_count": 4, "attention.head_count_kv": 2,
        "attention.sliding_window": 32, "attention.shared_kv_layers": 5, "attention.sliding_window_pattern": [1, 1, 1, 1, 0] * 2,
    }, 2621440, 18350080),
    "deepseek2": (COMPRESSED, 4718592, 75497472),
    "deepseek32": ({**COMPRESSED, "attention.indexer.key_length": 128, "attention.indexer.top_k": 131072}, 5898240, 92405760),
    "qwen35moe": ({**SMALL, **RECURRENT, "full_attention_interval": 2}, 2658304, 34115584),
    "mamba2": ({**SMALL, **RECURRENT, "ssm.inner_size": 512}, 2195456, 2195456),
}


def takes(m, tokens):
    return m["per_token"] * tokens + m["per_window_token"] * min(tokens, m["window"]) + m["fixed"]


@pytest.mark.parametrize("arch", MEASURED)
def test_matches_llama_cpp(arch):
    shape, short, long = MEASURED[arch]
    m = memory.context_memory({"general.architecture": arch, **{f"{arch}.{k}": v for k, v in shape.items()}})
    for tokens, size in ((2048, short), (32768, long)):
        mask = 2 * memory.BATCH * tokens
        assert takes(m, tokens) - mask * bool(m["per_token"]) == pytest.approx(size, rel=0.02, abs=200_000)


def test_a_known_model():
    """Llama 3.1 8B is known to take 1 GiB for 8,192 tokens."""
    shape = {"block_count": 32, "embedding_length": 4096, "attention.head_count": 32, "attention.head_count_kv": 8}
    m = memory.context_memory({"general.architecture": "llama", **{f"llama.{k}": v for k, v in shape.items()}})
    assert takes(m, 8192) == 2**30 + 2 * 512 * 8192


@pytest.mark.parametrize("shape", [
    {}, {"block_count": 0}, {"block_count": 10**9, "attention.head_count": 1}, {"block_count": "x"}, {**SMALL, "embedding_length": -256},
    {**SMALL, "attention.head_count_kv": [2]}, {**SMALL, "attention.sliding_window": "x", "attention.sliding_window_pattern": [1, 1]},
])
def test_odd_headers_give_no_answer(shape):
    assert memory.context_memory({"general.architecture": "llama", **{f"llama.{k}": v for k, v in shape.items()}}) is None


def test_shape_stops_before_the_tokenizer():
    data = header(0, shape={"block_count": 2, "attention.head_count_kv": [2, 0]})
    end = data.index(b"tokenizer.ggml.tokens") + len("tokenizer.ggml.tokens")
    assert gguf.shape(io.BytesIO(data[:end]))["llama.attention.head_count_kv"] == [2, 0]


def test_model_page_has_the_context(client, fake):
    url = "/api/hub/models/Acme/Tiny-GGUF"
    assert client.get(url).json()["memory"] is None  # the file does not say enough
    fake.repos["Acme/Shape-GGUF"] = {
        "Shape-Q8_0.gguf": header(50_000_000, shape=SMALL),
        "helper-Q4_0.gguf": header(1000, shape={**SMALL, "block_count": 1}),
    }
    found = client.get("/api/hub/models/Acme/Shape-GGUF").json()
    assert found["memory"] == {"per_token": 2048 + 1024, "window": 0, "per_window_token": 0, "fixed": 0}
    client.get("/api/hub/models/Acme/Shape-GGUF")
    assert sum(r[1].startswith("/Acme/Shape-GGUF/resolve/") for r in fake.requests) == 1


def test_a_gated_model_still_opens(client, fake):
    fake.repos["Acme/Shape-GGUF"] = {"Shape-Q4_0.gguf": header(1000, shape=SMALL)}
    fake.extra["Acme/Shape-GGUF"] = {"gated": "manual"}
    r = client.get("/api/hub/models/Acme/Shape-GGUF")
    assert r.status_code == 200 and r.json()["memory"] is None


def test_context_is_saved_next_to_the_other_choices(client):
    client.put("/api/auth/prefs", json={"vram_gb": 24, "ram_gb": 64})
    assert client.put("/api/auth/context", json={"context": 32768}).status_code == 200
    client.put("/api/auth/prefs", json={"vram_gb": 16, "ram_gb": 64})
    assert client.get("/api/auth/state").json()["user"]["prefs"] == {"vram_gb": 16, "ram_gb": 64, "context": 32768}
    assert client.put("/api/auth/context", json={"context": 5}).status_code == 422


def test_leaderboard_adds_the_context_to_older_answers(client, ranked):  # noqa: F811
    ranked.repos["Other/Mini-9B-GGUF"] = {"Mini-9B-Q4_0.gguf": header(1000, shape=SMALL)}
    client.put("/api/settings", json={"aa_api_key": "aa_good"})
    old = {"google/9b mini": {"repo": "Other/Mini-9B-GGUF", "at": time.time(), "quants": [{"quant": "Q4_0", "bits": 4, "size": 5}], "projector": 0}}
    (config.DATA_DIR / "leaderboard.json").write_text(json.dumps(old))
    first = client.get("/api/leaderboard").json()["models"][1]
    assert first["quants"] and first["memory"] is None  # still shown while it is looked up again
    board(client)
    while leaderboard._scan_lock.locked():
        time.sleep(0.02)
    assert board(client)["models"][1]["memory"]["per_token"] == 3072
