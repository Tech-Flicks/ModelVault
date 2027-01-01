import configparser
import json
import os
import re
import shlex
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import config, db, library, serving

from .fake_hub import gguf
from .test_app import REPO, add

Q4 = f"{REPO}/Tiny-Q4_K_M.gguf"


def text(name):
    return (config.MODELS_DIR / serving.FOLDER / serving.FILES[name]).read_text()


def ini():
    parsed = configparser.ConfigParser()
    parsed.read_string("[top]\n" + text("llama-cpp"))
    return {s: dict(parsed[s]) for s in parsed.sections() if s != "top"}


def commands():
    """{name: words} from the YAML, which is simple enough to read without a parser."""
    found = re.findall(r'^  (".*"):\n    cmd: (".*")$', text("llama-swap"), re.M)
    return {json.loads(n): shlex.split(json.loads(c)) for n, c in found}


def put(path, data=None, age=1000):
    full = config.MODELS_DIR / path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(data or gguf(1000))
    os.utime(full, (time.time() - age,) * 2)


def until(check):
    end = time.time() + 10
    while not check():
        assert time.time() < end
        time.sleep(0.02)


def turn_on(client, name, **extra):
    r = client.put(f"/api/servers/{name}", json=extra)
    assert r.status_code == 200, r.text
    return client.get("/api/servers").json()[name]


def test_nothing_is_written_until_it_is_turned_on(client, wait):
    wait(add(client, "Tiny-Q4_K_M.gguf")[0], "completed")
    serving.sync()
    assert client.get("/api/servers").json() == {}
    assert not (config.MODELS_DIR / serving.FOLDER).exists()
    assert client.get("/api/library").json()[0]["served"] is None


def test_downloads_come_and_go_by_themselves(client, wait):
    state = turn_on(client, "llama-swap", root="/data/models/", command="llama-server -ngl 99", context=8192)
    assert state["models"] == 0 and state["error"] is None
    assert state["file"] == "/data/models/modelvault-config/llama-swap.yaml"
    assert text("llama-swap").endswith("models: {}\n")
    turn_on(client, "llama-cpp")

    wait(add(client, "Tiny-Q4_K_M.gguf")[0], "completed")
    until(lambda: ini())
    assert ini() == {"Tiny-Q4_K_M": {"model": f"/models/{Q4}", "mmproj": f"/models/{REPO}/mmproj-F16.gguf"}}
    assert commands() == {"Tiny-Q4_K_M": [
        "llama-server", "-ngl", "99", "--port", "${PORT}", "--model", f"/data/models/{Q4}",
        "--mmproj", f"/data/models/{REPO}/mmproj-F16.gguf", "--ctx-size", "8192",
    ]}
    assert client.get("/api/library").json()[0]["served"] == {"name": "Tiny-Q4_K_M", "by": ["llama-swap", "llama.cpp"]}

    client.post("/api/library/delete", json={"keys": [Q4]})
    until(lambda: not ini() and not commands())


def test_a_split_model_is_listed_once_it_is_complete(client, fake, wait):
    turn_on(client, "llama-cpp")
    fake.delay.clear()
    job = add(client, "BF16/Tiny-BF16.gguf")[0]
    put(f"{REPO}/BF16/Tiny-BF16-00001-of-00002.gguf")
    put(f"{REPO}/BF16/Tiny-BF16-00002-of-00002.gguf")
    serving.sync()
    assert ini() == {}
    fake.delay.set()
    wait(job, "completed")
    until(lambda: ini())
    assert ini()["Tiny-BF16"]["model"] == f"/models/{REPO}/BF16/Tiny-BF16-00001-of-00002.gguf"


def test_an_update_does_not_take_a_model_off_the_list(client, fake, wait):
    wait(add(client, "Tiny-Q4_K_M.gguf")[0], "completed")
    turn_on(client, "llama-swap")
    before = text("llama-swap")
    fake.repos[REPO]["Tiny-Q4_K_M.gguf"] = gguf(300_000, seed=99)
    from app import hub
    hub.clear_cache()
    fake.delay.clear()
    job = add(client, "Tiny-Q4_K_M.gguf")[0]
    serving.sync()
    assert library.items()[0]["downloading"] and text("llama-swap") == before
    fake.delay.set()
    wait(job, "completed")


def test_only_what_llama_server_can_load(client):
    put("a/b/good.gguf")
    put("a/b/cut-00001-of-00002.gguf")
    put("a/b/broken.gguf", b"nope")
    put("a/c/fresh.gguf", age=0)
    put("a/d/mmproj-F16.gguf")
    put("a/e/painter.gguf", gguf(1000).replace(b"tokenizer.ggml.tokens", b"something.else.tokens"))
    state = turn_on(client, "llama-cpp")
    assert list(ini()) == ["good"] and state["models"] == 1
    assert {m["name"] for m in state["left_out"]} == {"cut", "broken", "painter"}


def test_names_stay_the_same(client):
    put("first/x/same.gguf", age=900)
    turn_on(client, "llama-cpp")
    put("older/x/same.gguf", age=5000)
    put("older/y/Same.gguf", age=4000)
    put("z/z/default.gguf")
    serving.sync()
    names = {s["model"].removeprefix("/models/"): n for n, s in ini().items()}
    assert names == {"first/x/same.gguf": "same", "older/x/same.gguf": "older/same", "older/y/Same.gguf": "older/y/Same",
                     "z/z/default.gguf": "z/default"}


def test_awkward_file_names(client):
    put("a/b/it's a $(model) [1].gguf")
    put("a/b/one#two.gguf")
    put("a/b/${env.HOME}.gguf")
    put("a/b/line\nbreak.gguf")
    turn_on(client, "llama-cpp")
    turn_on(client, "llama-swap")
    path = "/models/a/b/it's a $(model) [1].gguf"
    assert ini()["it-s-a-model-1"]["model"] == path
    assert commands()["it-s-a-model-1"][-1] == path
    assert commands()["one-two"][-1] == "/models/a/b/one#two.gguf"
    assert len(ini()) == 2 and len(commands()) == 2
    left = client.get("/api/servers").json()
    assert [m["name"] for m in left["llama-swap"]["left_out"]] == ["${env.HOME}", "line\nbreak"]
    assert "one#two" in [m["name"] for m in left["llama-cpp"]["left_out"]]


def test_embedding_and_reranking_models_get_their_option(client):
    def pooled(kind):
        # Turns the context length into a pooling type. Both are 32-bit numbers.
        old = struct.pack("<Q", 20) + b"llama.context_length" + struct.pack("<II", 4, 4096)
        return gguf(1000).replace(old, struct.pack("<Q", 18) + b"llama.pooling_type" + struct.pack("<II", 4, kind))

    put("a/b/embed.gguf", pooled(1))
    put("a/b/rank.gguf", pooled(4))
    put("a/b/chat.gguf", pooled(0))
    turn_on(client, "llama-cpp", context=4096)
    turn_on(client, "llama-swap", context=4096)
    assert [set(ini()[n]) - {"model"} for n in ("embed", "rank", "chat")] == [{"embedding"}, {"reranking"}, {"ctx-size"}]
    assert commands()["embed"][-1] == "--embedding" and commands()["rank"][-1] == "--reranking"


def test_headers_read_by_an_older_version_are_read_again(client):
    put("a/b/good.gguf")
    library.items()
    db.run("UPDATE gguf_cache SET info = json_remove(info, '$.pooling', '$.has_tokenizer')")
    turn_on(client, "llama-cpp")
    assert list(ini()) == ["good"]


def test_an_unchanged_list_is_not_written_again(client):
    put("a/b/good.gguf")
    turn_on(client, "llama-swap")
    path = config.MODELS_DIR / serving.FOLDER / "llama-swap.yaml"
    os.utime(path, (1, 1))
    client.post("/api/servers/sync")
    assert path.stat().st_mtime == 1


def test_a_file_of_someone_else_is_left_alone(client):
    put(f"{serving.FOLDER}/llama-swap.yaml", b"models: {}\n")
    state = turn_on(client, "llama-swap")
    assert "left alone" in state["error"]
    assert text("llama-swap") == "models: {}\n"


def test_a_missing_volume_does_not_empty_the_list(client):
    put("a/b/good.gguf")
    turn_on(client, "llama-cpp")
    before = text("llama-cpp")
    (config.MODELS_DIR / "a").rename(config.DATA_DIR / "a")
    (config.MODELS_DIR / ".modelvault").rename(config.DATA_DIR / "gone")
    client.post("/api/servers/sync")
    assert text("llama-cpp") == before
    assert "not available" in client.get("/api/servers").json()["llama-cpp"]["error"]


def test_turning_it_off_keeps_the_file(client):
    put("a/b/good.gguf")
    turn_on(client, "llama-cpp")
    client.delete("/api/servers/llama-cpp")
    put("a/b/more.gguf")
    serving.sync()
    assert list(ini()) == ["good"] and client.get("/api/servers").json() == {}


@pytest.mark.parametrize("body", [
    {"root": "models"}, {"root": "/a\nb"}, {"root": "/${x}"}, {"command": "llama-server 'x"}, {"command": "a\nb"}, {"context": -1},
])
def test_bad_llama_swap_settings(client, body):
    assert client.put("/api/servers/llama-swap", json=body).status_code == 422


@pytest.mark.parametrize("body", [{"root": "/a#b"}, {"url": "nas:8080"}, {"url": "http://nas/?x=1"}])
def test_bad_llama_cpp_settings(client, body):
    assert client.put("/api/servers/llama-cpp", json=body).status_code == 422


def test_a_windows_path(client):
    put("a/b/good.gguf")
    turn_on(client, "llama-swap", root="D:\\models\\")
    assert commands()["good"][-1] == "D:/models/a/b/good.gguf"


def test_llama_cpp_is_told_to_reload(client):
    asked, listed = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            asked.append(self.path)
            body = json.dumps({"data": [{"id": n} for n in listed]}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    put("a/b/good.gguf")
    try:
        state = turn_on(client, "llama-cpp", url=f"http://127.0.0.1:{server.server_port}/v1/")
        assert asked == ["/models?reload=1"] and "does not use this file" in state["reload_error"]
        listed.append("good")
        serving.sync()  # a failure is tried again
        assert client.get("/api/servers").json()["llama-cpp"]["reload_error"] is None
        serving.sync()
        assert len(asked) == 2
    finally:
        server.shutdown()
        server.server_close()
    put("a/b/more.gguf")
    serving.sync()
    assert "Could not reach" in client.get("/api/servers").json()["llama-cpp"]["reload_error"]
