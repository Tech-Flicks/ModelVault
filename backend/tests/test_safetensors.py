import json

import pytest

from app import config, db, hub, library, safetensors, serving

from .fake_hub import gguf as header
from .fake_hub import safetensors as weights
from .test_app import add, on_disk
from .test_memory import SMALL

LLM, PIPE, COMFY = "Acme/Tiny-8B", "Acme/Painter", "Acme/Painter_ComfyUI"
CONFIG = json.dumps({"model_type": "qwen3", "max_position_embeddings": 40960}).encode()


def files(*paths, size=10):
    return [{"path": p, "size": size, "sha256": "x"} for p in paths]


def group(*paths, index=None, name="Repo"):
    asked = []

    def read_index(path):
        asked.append(path)
        return index

    return {v["key"]: v for v in safetensors.group(files(*paths), read_index, name)}, asked


def names(v):
    return {f["path"] for f in v["files"]}


def test_a_model_is_its_shards_and_the_small_files():
    found, asked = group(
        "config.json", "generation_config.json", "tokenizer.json", "merges.txt", "chat_template.jinja", "LICENSE", "README.md", "logo.png",
        "model-00001-of-000002.safetensors", "model-00002-of-000002.safetensors", "model.safetensors.index.json",
        "pytorch_model.bin", "pytorch_model.bin.index.json", "1_Pooling/config.json",
    )
    (v,) = found.values()
    assert v["key"] == "model.safetensors" and v["format"] == "folder" and v["complete"] and v["shards"] == 2 and not asked
    assert names(v) == {
        "config.json", "generation_config.json", "tokenizer.json", "merges.txt", "chat_template.jinja", "LICENSE", "1_Pooling/config.json",
        "model-00001-of-000002.safetensors", "model-00002-of-000002.safetensors", "model.safetensors.index.json",
    }
    assert [f["path"] for f in v["files"]][0] == "model-00001-of-000002.safetensors" and v["files"][-1]["path"] == "config.json"


@pytest.mark.parametrize("shards", [
    ("model-1-of-2.safetensors", "model-2-of-2.safetensors"),
    ("model.safetensors-00001-of-00002.safetensors", "model.safetensors-00002-of-00002.safetensors"),
])
def test_other_ways_to_number_shards(shards):
    (v,) = group("config.json", *shards)[0].values()
    assert v["complete"] and v["key"] == "model.safetensors"
    (v,) = group("config.json", shards[0])[0].values()
    assert not v["complete"]


def test_shards_that_count_from_zero():
    shards = [f"model-0000{i}-of-00002.safetensors" for i in range(3)]  # gpt-oss: three files that say "of 2"
    (v,) = group("config.json", "model.safetensors.index.json", *shards, index=set(shards))[0].values()
    assert v["complete"] and v["shards"] == 3
    (v,) = group("config.json", "model.safetensors.index.json", *shards[:2], index=set(shards))[0].values()
    assert not v["complete"]


def test_extra_weights_are_looked_up_in_the_index():
    paths = ("config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors", "mtp.safetensors", "comfy_fp8.safetensors")
    found, asked = group(*paths, index={"model-00001-of-00001.safetensors", "mtp.safetensors"})
    assert asked == ["model.safetensors.index.json"]
    assert "mtp.safetensors" in names(found["model.safetensors"]) and found["comfy_fp8.safetensors"]["format"] == "file"
    found, _ = group(*paths, index={"model-00001-of-00001.safetensors", "mtp.safetensors", "gone.safetensors"})
    assert not found["model.safetensors"]["complete"]
    assert {"mtp.safetensors", "comfy_fp8.safetensors"} <= names(group(*paths)[0]["model.safetensors"])  # unreadable: take all


def test_mistral_publishes_everything_twice():
    found, _ = group(
        "config.json", "params.json", "tekken.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json", "consolidated.safetensors",
    )
    assert "consolidated.safetensors" not in names(found["model.safetensors"])
    other = found["consolidated.safetensors"]
    assert other["label"] == "Mistral format" and "tekken.json" in names(other) and "model.safetensors.index.json" not in names(other)


def test_sentence_transformers_modules_belong_to_the_model():
    (v,) = group("config.json", "modules.json", "model.safetensors", "2_Dense/config.json", "2_Dense/model.safetensors")[0].values()
    assert "2_Dense/model.safetensors" in names(v) and v["complete"]


PIPELINE = (
    "model_index.json", "unet/config.json", "vae/config.json", "text_encoder/config.json", "scheduler/scheduler_config.json", "tokenizer/vocab.json",
)


def test_pipeline_in_two_precisions_and_a_single_file():
    sizes = files(
        *PIPELINE, "unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors", "text_encoder/model.fp16.safetensors", "painter-v1.safetensors", "ae.safetensors",
    )
    for f in sizes:
        f["size"] = 100 if "unet" in f["path"] else 10
    full, half, ae, single = sorted(safetensors.group(sizes, None, "Painter"), key=lambda v: (v["format"] == "file", v["label"]))
    assert full["label"] == "Diffusers" and not any("fp16" in p for p in names(full))
    assert half["label"] == "FP16" and "vae/diffusion_pytorch_model.safetensors" in names(half) and "text_encoder/model.safetensors" not in names(half)
    assert {"tokenizer/vocab.json", "scheduler/scheduler_config.json"} <= names(half)
    assert (ae["part"], single["part"]) == ("vae", None) and single["format"] == "file"


@pytest.mark.parametrize("path, part, quant", [
    ("split_files/diffusion_models/wan2.1_fp8_e4m3fn_scaled.safetensors", "diffusion_models", "FP8_E4M3FN_SCALED"),
    ("split_files/text_encoders/umt5_xxl_bf16.safetensors", "text_encoders", "BF16"),
    ("unet/x.safetensors", "diffusion_models", None),
    ("clip_l.safetensors", "text_encoders", None),
    ("style-lora-v2.safetensors", "loras", None),
    ("explorations.safetensors", None, None),
    ("sd_xl_base_1.0_0.9vae.safetensors", None, None),
])
def test_single_files_know_their_comfyui_folder(path, part, quant):
    (v,) = group(path)[0].values()
    assert (v["format"], v["part"], v["quant"]) == ("file", part, quant)


def test_lora_adapter():
    (v,) = group("adapter_config.json", "adapter_model.safetensors", "README.md")[0].values()
    assert v["kind"] == "adapter" and v["label"] == "LoRA" and len(v["files"]) == 2


# In the app


@pytest.fixture
def repos(fake):
    fake.repos[LLM] = {
        "model-00001-of-00002.safetensors": weights(200_000, seed=1), "model-00002-of-00002.safetensors": weights(100_000, seed=2),
        "model.safetensors.index.json": b'{"weight_map": {}}', "config.json": CONFIG, "tokenizer.json": b"{}", "merges.txt": b"",
        "original/consolidated.safetensors": weights(300_000, seed=3), "original/params.json": b"{}",
    }
    fake.repos[PIPE] = {
        "model_index.json": b"{}", "unet/config.json": b"{}", "vae/config.json": b'{"a": 1}',
        "unet/diffusion_pytorch_model.safetensors": weights(200_000, seed=4), "unet/diffusion_pytorch_model.fp16.safetensors": weights(100_000, seed=5),
        "vae/diffusion_pytorch_model.safetensors": weights(50_000, seed=6),
    }
    fake.repos[COMFY] = {
        "split_files/diffusion_models/painter_fp8.safetensors": weights(150_000, seed=7),
        "split_files/vae/painter_vae.safetensors": weights(20_000, seed=8),
    }
    return fake.repos


def fetch(client, wait, repo, *keys):
    for job in add(client, *keys, repo=repo):
        done = wait(job, "completed", "failed")
        assert done["status"] == "completed", done["error"]
    return done


def test_search_by_format(client, repos):
    ids = [m["id"] for m in client.get("/api/hub/search?format=safetensors&q=acme").json()["models"]]
    assert ids == [LLM, PIPE, COMFY]
    assert client.get("/api/hub/search?q=tiny").json()["models"][0]["id"] == "Acme/Tiny-GGUF"
    assert client.get("/api/hub/search?format=zip").status_code == 422


def test_download_a_model_folder(client, wait, repos):
    m = client.get(f"/api/hub/models/{LLM}").json()
    (v,) = m["variants"]
    assert v["label"] == "BF16" and m["params"] == 8e9 and m["architecture"] == "qwen3"
    assert fetch(client, wait, LLM, v["key"])["label"] == "BF16"
    here = {n: d for n, d in repos[LLM].items() if not n.startswith("original/")}
    assert on_disk() == sorted(f"{LLM}/{n}" for n in here)
    assert all((config.MODELS_DIR / LLM / n).read_bytes() == d for n, d in here.items())
    (item,) = client.get("/api/library").json()
    assert item["key"] == f"{LLM}/model.safetensors" and item["complete"] and item["name"] == "Tiny-8B" and item["quant"] == "BF16"
    assert item["info"]["params"] == 300_000 and item["info"]["context_length"] == 40960 and item["info"]["architecture"] == "qwen3"
    assert client.get("/api/storage").json()["models"] == sum(map(len, here.values())) == item["size"] == item["frees"]
    assert client.post("/api/library/delete", json={"keys": [item["key"]]}).json()["deleted"] == 1
    assert on_disk() == []


def test_model_servers_do_not_list_safetensors(client, wait, repos):
    assert client.put("/api/servers/llama-cpp", json={}).status_code == 200
    fetch(client, wait, LLM, "model.safetensors")
    serving.sync()
    state = client.get("/api/servers").json()["llama-cpp"]
    assert state["models"] == 0 and state["left_out"] == []
    assert client.get("/api/library").json()[0]["served"] is None


def test_headers_are_read_once(client, wait, repos, monkeypatch):
    fetch(client, wait, LLM, "model.safetensors")
    library.items()
    for reader in ("read", "read_config", "read_index"):
        monkeypatch.setattr(safetensors, reader, None)
    assert library.items()[0]["info"]["params"] == 300_000


def test_context_memory_comes_from_the_gguf_file(client, fake, repos):
    repos["Acme/Mixed"] = {"Mixed-Q4_0.gguf": header(1000, shape=SMALL), "model.safetensors": weights(200_000), "config.json": CONFIG}
    assert client.get("/api/hub/models/Acme/Mixed").json()["memory"]["per_token"] == 2048 + 1024
    assert client.get(f"/api/hub/models/{LLM}").json()["memory"] is None
    assert not any(r[1].startswith(f"/{LLM}/resolve/") and "model-" in r[1] for r in fake.requests)


def test_a_changed_configuration_is_an_update(client, wait, repos):
    fetch(client, wait, LLM, "model.safetensors")
    assert client.get("/api/library/updates").json() == []
    repos[LLM]["config.json"] = CONFIG.replace(b"40960", b"20480")  # the same size
    hub.clear_cache()
    (u,) = client.get("/api/library/updates").json()
    assert u["remote_key"] == "model.safetensors" and u["name"] == "Tiny-8B BF16"
    fetch(client, wait, LLM, u["remote_key"])
    assert (config.MODELS_DIR / LLM / "config.json").read_bytes() == repos[LLM]["config.json"]
    assert client.get("/api/library/updates").json() == []


def test_deleting_one_precision_keeps_what_the_other_needs(client, wait, repos):
    full, half = "unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors"
    fetch(client, wait, PIPE, full, half)
    items = {i["key"]: i for i in client.get("/api/library").json()}
    assert set(items) == {f"{PIPE}/{full}", f"{PIPE}/{half}"}
    assert items[f"{PIPE}/{full}"]["frees"] == len(repos[PIPE][full])
    plan = client.post("/api/library/delete/preview", json={"keys": [f"{PIPE}/{full}"]}).json()
    assert plan["frees"] == len(repos[PIPE][full])
    client.post("/api/library/delete", json={"keys": [f"{PIPE}/{full}"]})
    (left,) = client.get("/api/library").json()
    assert left["complete"] and len(on_disk()) == len(repos[PIPE]) - 1
    client.post("/api/library/delete", json={"keys": [left["key"]]})
    assert on_disk() == []


def test_shared_pipeline_keeps_its_folders(client, wait, repos):
    fetch(client, wait, PIPE, "unet/diffusion_pytorch_model.fp16.safetensors")
    (item,) = client.get("/api/library").json()
    token = client.post("/api/shares", json={"key": item["key"]}).json()["token"]
    shared = {f["name"] for f in client.get(f"/api/public/shares/{token}").json()["files"]}
    assert shared == set(repos[PIPE]) - {"unet/diffusion_pytorch_model.safetensors"}


def test_comfyui_files_one_at_a_time(client, wait, repos):
    vae = "split_files/vae/painter_vae.safetensors"
    assert fetch(client, wait, COMFY, vae)["label"] == "painter_vae"
    (item,) = client.get("/api/library").json()
    assert on_disk() == [f"{COMFY}/{vae}"] and item["part"] == "vae" and item["format"] == "file" and item["can_verify"]


def test_models_copied_in_by_hand(client):
    root = config.MODELS_DIR
    flat = {
        "loras/flux/style.safetensors": weights(100, tensor="lora_unet_down.weight"),
        "SDXL/model_index.json": b"{}", "SDXL/unet/config.json": b"{}", "SDXL/unet/diffusion_pytorch_model.safetensors": weights(200),
        "mine/model.safetensors": weights(100)[:-20], "mine/config.json": CONFIG, "notes/todo.txt": b"x", "secret.json": b"{}",
    }
    for name, data in flat.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    items = {i["name"]: i for i in client.get("/api/library").json()}
    assert set(items) == {"style", "SDXL", "mine"}
    assert items["style"]["part"] == "loras" and items["style"]["repo_guess"] is None
    assert items["SDXL"]["kind"] == "pipeline" and len(items["SDXL"]["files"]) == 3
    assert "not complete" in items["mine"]["info"]["error"]
    assert client.get("/api/library/file", params={"path": "secret.json"}).status_code == 404


def test_a_database_from_before_gets_the_new_column(client):
    db.run("ALTER TABLE files DROP COLUMN blob")
    db.init()
    assert any(c["name"] == "blob" for c in db.all("PRAGMA table_info(files)"))
