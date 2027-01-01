"""Check ModelVault against the real Hugging Face. Downloads about 80 MB.

    cd backend && python -m tests.live_check
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

_tmp = tempfile.TemporaryDirectory()
os.environ["MODELS_DIR"] = f"{_tmp.name}/models"
os.environ["DATA_DIR"] = f"{_tmp.name}/data"
Path(_tmp.name, "models").mkdir()

from app import config, db, downloader, hub, leaderboard, library, scores  # noqa: E402

REPO = "ggml-org/models"
SPLIT = "tinyllamas/split/stories15M-q8_0.gguf"
SINGLE = "tinyllamas/stories15M-q8_0.gguf"
manager = downloader.manager


def check(name: str, ok, detail="") -> None:
    print(("ok   " if ok else "FAIL ") + name, detail, flush=True)
    if not ok:
        manager.shutdown()
        sys.exit(1)


def job(job_id: int) -> dict:
    return next(j for j in manager.list() if j["id"] == job_id)


def finish(job_id: int) -> dict:
    end = time.time() + 300
    while time.time() < end and job(job_id)["status"] not in ("completed", "failed"):
        time.sleep(0.1)
    return job(job_id)


def main() -> None:
    db.init()
    downloader.CHUNK = 1024 * 1024

    page = hub.search(sort="downloads")
    check("search returns models", len(page["models"]) == hub.PAGE)
    first = page["models"][0]
    check("results carry details", first["downloads"] and first["likes"] is not None and first["updated_at"], first["id"])
    check("results carry parameters", any(m["params"] for m in page["models"]))
    check("some results name a base model", any(m["base_model"] for m in page["models"]))
    more = hub.search(sort="downloads", cursor=page["cursor"])
    check("next page is different", {m["id"] for m in more["models"]}.isdisjoint(m["id"] for m in page["models"]))
    found = hub.search("qwen", "downloads", size="max:4B")["models"]
    sizes = [m["params"] for m in found if m["params"]]
    check("name and size filters work", found and all("qwen" in m["id"].lower() for m in found) and max(sizes) < 5e9, max(sizes))

    m = hub.model("bartowski/SmolLM2-135M-Instruct-GGUF")
    check("quants are listed", {"Q4_K_M", "Q8_0"} <= {v["quant"] for v in m["variants"]}, len(m["variants"]))
    check("files carry checksums", all(f["sha256"] and f["size"] for v in m["variants"] for f in v["files"]))
    context = hub.context_memory(m)
    check("context memory comes from the file's header", context and context["per_token"] == 30 * 3 * 64 * 2 * 2 + 1024, context)
    check("model card loads", len(hub.readme(m["id"])) > 200 and not hub.readme(m["id"]).startswith("---"))
    check("GGUF versions of a base model", hub.quantizations_of("HuggingFaceTB/SmolLM2-135M-Instruct"))
    check("organization logo", hub.logo("Qwen"))
    check("user logo", hub.logo("bartowski"))

    # Safetensors: each of these publishes its files differently.
    page = hub.search(sort="downloads", format="safetensors")
    check("search finds safetensors", len(page["models"]) == hub.PAGE and any(m["params"] for m in page["models"]))
    found = hub.search("qwen", "downloads", size="max:4B", format="safetensors")["models"]
    check("size filter works for safetensors", found and max(m["params"] or 0 for m in found) < 5e9, [m["id"] for m in found][:5])
    for repo, label in [("Qwen/Qwen3-8B", "BF16"), ("deepseek-ai/DeepSeek-V3", None), ("moonshotai/Kimi-K2-Instruct", None),
                        ("openai/gpt-oss-20b", None), ("Qwen/Qwen2.5-7B-Instruct-AWQ", "AWQ"), ("sentence-transformers/all-MiniLM-L6-v2", None)]:
        m = hub.model(repo)
        folders = [v for v in m["variants"] if v["format"] == "folder"]
        names = {f["path"] for v in folders for f in v["files"]}
        check(f"{repo} is one model", len(folders) == 1 and folders[0]["complete"] and "config.json" in names and label in (None, folders[0]["label"]),
              [(v["key"], v["label"], v["shards"], len(v["files"]), f"{v['size'] / 1e9:.1f} GB") for v in m["variants"]])
    m = hub.model("mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    check("Mistral's two formats are kept apart", {v["kind"] for v in m["variants"]} == {"model", "mistral"} and all(v["complete"] for v in m["variants"]),
          [(v["key"], v["label"], len(v["files"])) for v in m["variants"]])
    m = hub.model("stabilityai/stable-diffusion-xl-base-1.0")
    check("a pipeline in two precisions, and single files", {"Diffusers", "FP16"} <= {v["label"] for v in m["variants"]} and any(v["format"] == "file" for v in m["variants"]),
          [(v["key"], v["label"], v["part"], len(v["files"]), f"{v['size'] / 1e9:.1f} GB") for v in m["variants"]])
    m = hub.model("Comfy-Org/Wan_2.1_ComfyUI_repackaged")
    check("ComfyUI files know their folder", {"diffusion_models", "text_encoders", "vae"} <= {v["part"] for v in m["variants"]} and all(v["format"] == "file" for v in m["variants"]),
          [(v["name"], v["part"], v["quant"]) for v in m["variants"]][:6])

    m = hub.model("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
    check("quants that share a table are complete", m["variants"] and all(v["complete"] and v["table_part"] for v in m["variants"]),
          [v["quant"] for v in m["variants"]])
    check("the table is chosen by default", any(k.startswith("ngram/") for k in m["default_companions"]), m["default_companions"])

    check("a mixed model has context memory", hub.context_memory(m), hub.context_memory(m))

    # Artificial Analysis needs a key, so use their spelling of some names with made-up scores.
    names = [("Qwen4 35B A3B (Xhigh)", "Alibaba"), ("Qwen3.5 122B A10B (Reasoning)", "Alibaba"), ("Gemma 4 31B (Reasoning)", "Google"),
             ("gpt-oss-120b (High)", "OpenAI"), ("Llama 3.3 Instruct 70B", "Meta")]
    listed = [{"name": n, "slug": n, "creator": c, "score": 50 - i, "coding": None, "agentic": None} for i, (n, c) in enumerate(names)]
    scores._file().write_text(json.dumps({"at": time.time(), "version": 0, "models": listed}))
    db.set_setting("aa_api_key", "unused")
    check("scores match the repository with a shared table", scores.annotate([m])[0]["aa"])
    ranked = scores.search("", "", "", "", "")["models"]
    check("sorting by score finds every model", [r["aa"]["rank"] for r in ranked] == [1, 2, 3, 4, 5], [r["id"] for r in ranked])
    found = scores.search("qwen4", "", "", "", "")["models"]
    check("a search can be sorted by score", found, [r["id"] for r in found][:8])
    end = time.time() + 60
    while (board := leaderboard.view())["checking"] and time.time() < end:
        time.sleep(0.2)
    check("the leaderboard links every open model", all(m["repo"] for m in board["models"]), [m["repo"] for m in board["models"]])
    check("the leaderboard knows their sizes", all(any(q["bits"] == 4 and q["size"] > 1e9 for q in m["quants"]) for m in board["models"]),
          [(len(m["quants"]), m["projector"]) for m in board["models"]])
    check("the leaderboard knows their context memory", all(m["memory"] and m["context_length"] for m in board["models"]),
          [(m["repo"], m["memory"], m["context_length"]) for m in board["models"]])
    oss = next(m for m in board["models"] if "gpt-oss-120b" in m["repo"])
    # 36 layers of 8 heads, keys and values of 64, every other one with a window of 128 tokens
    check("it is the model's own and not a helper's", oss["memory"] == {
        "per_token": 18 * 8 * 128 * 2 + 1024, "window": 1024, "per_window_token": 18 * 8 * 128 * 2, "fixed": 0}, oss["memory"])
    makers = ["Anthropic", "OpenAI", "Google", "Meta", "xAI", "Amazon", "NVIDIA", "Mistral", "DeepSeek", "Kimi", "MiniMax", "Z AI",
              "Tencent", "Thinking Machines", "Upstage", "Microsoft", "IBM", "Cohere", "Xiaomi"]
    missing = [m for m in makers if not hub.logo(leaderboard.logo_org(m))]
    check("makers have a logo", not missing, missing)
    db.set_setting("aa_api_key", "")

    manager.start()
    (split,) = manager.add(REPO, "main", [SPLIT], None, "check")
    done = finish(split)
    check("split model downloads", done["status"] == "completed", f"{done['engine']} {done['error'] or ''}")
    check("it came over Xet", done["engine"] == "xet")

    # Pause a Xet download in the middle, then continue it.
    db.set_setting("speed_limit_mbps", 4)
    (single,) = manager.add(REPO, "main", [SINGLE], None, "check")
    while job(single)["done_bytes"] < 6_000_000:
        time.sleep(0.05)
    manager.pause(single)
    while single in manager.tasks:
        time.sleep(0.05)
    kept = job(single)["done_bytes"]
    check("pause keeps finished parts", 5_000_000 < kept < 26_000_000, kept)
    db.set_setting("speed_limit_mbps", 0)
    manager.resume(single)
    check("Xet download resumes", finish(single)["status"] == "completed", job(single)["error"] or "")

    library.delete([f"{REPO}/{SINGLE}"])
    db.set_setting("engine", "http")
    (plain,) = manager.add(REPO, "main", [SINGLE], None, "check")
    done = finish(plain)
    check("plain HTTPS download", done["status"] == "completed" and done["engine"] == "http", done["error"] or "")

    tiny = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    (v,) = [v for v in hub.model(tiny)["variants"] if v["format"] == "folder"]
    (folder,) = manager.add(tiny, "main", [v["key"]], None, "check")
    done = finish(folder)
    check("a safetensors model downloads with its small files", done["status"] == "completed", done["error"] or [f["path"] for f in done["files"]])
    (item,) = [i for i in library.items() if i["format"] == "folder"]
    check("the library reads it", item["complete"] and item["info"].get("params") and item["info"].get("context_length"), item["info"])
    check("it counts as up to date", not library.updates())
    library.delete([item["key"]])
    check("deleting it leaves nothing behind", not (config.MODELS_DIR / tiny).exists())

    items = library.items()
    check("library reads both models", len(items) == 2 and all(i["complete"] and i["info"].get("params") for i in items))
    leftovers = [p for p in config.PARTIAL_DIR.rglob("*") if p.is_file()]
    check("no partial files are left", not leftovers)
    manager.shutdown()


if __name__ == "__main__":
    main()
