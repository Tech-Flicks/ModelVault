"""What is on the volume. The folder is the source of truth, the database only adds detail.

Models copied in by hand or by another tool therefore show up too.
"""

import hashlib
import json
import os
import shutil
import stat
import threading
import time
from collections import Counter

from fastapi import HTTPException

from . import config, db, gguf, hub, quants, safetensors
from .downloader import manager, sha256_file

SKIP_DIRS = {"@eaDir", "#recycle", "#snapshot", "lost+found", "$RECYCLE.BIN"}

checks: dict[str, dict] = {}  # running and finished integrity checks, by model key
_checks_lock = threading.Lock()


def _scan() -> dict[str, list[dict]]:
    """Model files by model folder, as paths relative to the volume."""
    folders: dict[str, list[dict]] = {}
    beside: list[str] = []  # configuration and tokenizers, which only count next to safetensors
    tops: set[str] = set()

    def add(rel: str) -> None:
        full = os.path.join(config.MODELS_DIR, rel)
        try:
            st = os.stat(full, follow_symlinks=False)
        except OSError:
            return
        if stat.S_ISREG(st.st_mode):
            folders.setdefault(_folder(rel.rpartition("/")[0]), []).append(
                {"path": rel, "size": st.st_size, "mtime": st.st_mtime, "inode": (st.st_dev, st.st_ino), "links": st.st_nlink})

    for root, dirs, names in os.walk(config.MODELS_DIR):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
        for name in names:
            low = name.lower()
            if name.startswith(".") or not (low.endswith((".gguf", safetensors.EXT)) or safetensors.is_support(name)):
                continue
            rel = os.path.relpath(os.path.join(root, name), config.MODELS_DIR).replace(os.sep, "/")
            if low.endswith(".gguf"):
                add(rel)
            elif low.endswith(safetensors.EXT):
                add(rel)
                tops.add(rel.split("/")[0])
            else:
                beside.append(rel)
    for rel in beside:
        if "/" in rel and rel.split("/")[0] in tops:
            add(rel)
    return folders


def _folder(path: str) -> str:
    return "/".join(path.split("/")[:2])


def _cached(f: dict, cache: dict, read) -> dict:
    """What a file says about itself, read again only when the file changed."""
    hit = cache.get(f["path"])
    if hit and hit["size"] == f["size"] and hit["mtime"] == f["mtime"]:
        info = json.loads(hit["info"])
        if "pooling" in info or "error" in info or not f["path"].lower().endswith(".gguf"):  # else read before 0.4.0, which kept less
            return info
    try:
        info = read(config.MODELS_DIR / f["path"])
    except OSError as e:
        info = {"error": e.strerror or str(e)}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        info = {"error": str(e)}
    db.run("INSERT OR REPLACE INTO gguf_cache VALUES (?, ?, ?, ?)", (f["path"], f["size"], f["mtime"], json.dumps(info)))
    return info


def _describe(v: dict, cache: dict) -> dict:
    """The same details for a safetensors model that a GGUF header gives."""
    types: Counter = Counter()
    info: dict = {}
    for f in v["files"][: v["weights"]]:
        header = _cached(f, cache, safetensors.read)
        if "error" in header:
            return {"error": f"{f['path'].split('/')[-1]}: {header['error']}"}
        types.update(header["types"])
        info.setdefault("content", header["content"])
    info.update(safetensors.summary(types))
    wanted = "/".join(filter(None, (v["root"], "config.json")))
    if config_file := next((f for f in v["files"][v["weights"] :] if f["path"] == wanted), None):
        about = _cached(config_file, cache, safetensors.read_config)
        info.update({k: about[k] for k in ("architecture", "context_length") if about.get(k)})
    return info


def _found(folders: dict[str, list[dict]], cache: dict) -> list[tuple[str, dict, list[dict]]]:
    """Every model on the volume, as (folder, model, companions)."""
    out = []
    for folder, files in folders.items():
        variants, companions = quants.group(files)
        out += [(folder, v, companions) for v in variants]
    everything = {f["path"]: f for files in folders.values() for f in files if not f["path"].lower().endswith(".gguf")}

    def read_index(path: str) -> set[str] | None:
        listed = _cached(everything[path], cache, lambda p: {"files": safetensors.read_index(p)})
        return set(listed["files"]) if "files" in listed else None

    # Not folder by folder, because a pipeline's components can sit in folders of their own.
    for v in safetensors.group(list(everything.values()), read_index):
        out.append((_folder(v["root"]), v, []))
    return out


def items(folders: dict[str, list[dict]] | None = None) -> list[dict]:
    known = {r["path"]: r for r in db.all("SELECT * FROM files")}
    cache = {r["path"]: r for r in db.all("SELECT * FROM gguf_cache")}
    busy = manager.busy_paths()
    found = _found(_scan() if folders is None else folders, cache)
    users = Counter(f["path"] for _, v, _ in found for f in v["files"])
    out = []
    for folder, v, companions in found:
        first = v["files"][0]
        rec = known.get(first["path"])
        plain = v["format"] == "gguf"
        info = _cached(first, cache, gguf.read) if plain else _describe(v, cache)
        if v["format"] == "folder" and v["kind"] == "model" and not v["quant"]:
            v["quant"] = info.get("dtype")
            v["label"] = v["quant"] or v["label"]
        # `loras/flux` in a ComfyUI models folder is not somebody's repository.
        looks_like_repo = folder.count("/") == 1 and hub.REPO.match(folder) and (plain or folder.split("/")[0].lower() not in safetensors.PARTS)
        out.append(
            {
                "key": v["key"],
                "format": v["format"],
                "kind": v.get("kind"),
                "root": v.get("root"),
                # The tensors inside say more than a file's name does, but not more than the folder it was put in.
                "part": safetensors.folder_part(v["root"]) or info.get("content") or v["part"] if v["format"] == "file" else None,
                "folder": folder,
                "name": v["name"],
                "repo": rec["repo"] if rec else None,
                "repo_guess": folder if looks_like_repo else None,
                "logo_org": rec["logo_org"] if rec else folder.split("/")[0] if looks_like_repo else None,
                "quant": v["quant"],
                "label": v["quant"] or "" if plain else v["label"],
                "size": v["size"],
                # What another model uses too stays on disk until the last one is deleted.
                "frees": sum(f["size"] for f in v["files"] if f["links"] == 1 and users[f["path"]] == 1),
                "files": [{"path": f["path"], "size": f["size"]} for f in v["files"]],
                "parts": v.get("weights", len(v["files"])),
                "shards": v["shards"],
                "complete": v["complete"],
                "downloading": any(f["path"] in busy for f in v["files"]),
                "companions": [
                    {"name": c["name"], "kind": c["kind"], "size": c["size"],
                     "files": [{"path": f["path"], "size": f["size"]} for f in c["files"]]}
                    for c in companions
                ],
                "added_at": rec["downloaded_at"] if rec else max(f["mtime"] for f in v["files"]),
                "verified_at": rec["verified_at"] if rec else None,
                "can_verify": bool(rec and rec["sha256"]),
                "info": info,
                "check": checks.get(v["key"]),
            }
        )
    out.sort(key=lambda i: -i["added_at"])
    return out


def find(key: str) -> dict:
    # Only keys that a scan produced are accepted, so a request can never name a path outside the volume.
    for item in items():
        if item["key"] == key:
            return item
    raise HTTPException(404, "That model is no longer in the models folder.")


def file(path: str):
    for files in _scan().values():
        if any(f["path"] == path for f in files):
            return config.MODELS_DIR / path
    raise HTTPException(404, "That file is no longer in the models folder.")


def _frees(paths: set[str], files: dict[str, dict]) -> int:
    """Bytes the disk gets back once these paths are gone.

    A file with several hard links goes away with its last name. That name may also be somewhere
    ModelVault does not look, so only finding every one of them counts.
    """
    names = Counter(files[p]["inode"] for p in paths)
    gone = {files[p]["inode"] if files[p]["links"] > 1 else p: files[p]["size"]
            for p in paths if files[p]["links"] == 1 or names[files[p]["inode"]] >= files[p]["links"]}
    return sum(gone.values())


def _plan(keys: list[str]) -> tuple[dict[str, list[dict]], dict[str, set[str]], dict[str, dict]]:
    """What deleting these models involves: (models by folder, companions to remove by folder, files by path)."""
    folders = _scan()
    everything = items(folders)
    wanted = set(keys)
    chosen: dict[str, list[dict]] = {}
    for i in everything:
        if i["key"] in wanted:
            if i["downloading"]:
                raise HTTPException(409, f"{i['name']} is still downloading. Cancel the download first.")
            chosen.setdefault(i["folder"], []).append(i)
    if len(wanted) != sum(map(len, chosen.values())):
        raise HTTPException(404, "That model is no longer in the models folder." if len(wanted) == 1
                            else "Some of these models are no longer in the models folder. Choose again.")
    busy = manager.busy_paths()
    # Two precisions of one model share their configuration, and sometimes more than that.
    kept = {f["path"] for i in everything if i["key"] not in wanted for f in i["files"]} | busy
    for models in chosen.values():
        for i in models:
            i["remove"] = [f["path"] for f in i["files"] if f["path"] not in kept]
    companions = {}
    for folder, models in chosen.items():
        # Companions serve every model in the folder, so they go with the last one.
        last = not any(i["folder"] == folder and i["key"] not in wanted and i["format"] == "gguf" for i in everything)
        if last and not any(p.startswith(folder + "/") for p in busy):
            companions[folder] = {f["path"] for i in models for c in i["companions"] for f in c["files"]}
    return chosen, companions, {f["path"]: f for files in folders.values() for f in files}


def preview_delete(keys: list[str]) -> dict:
    chosen, companions, files = _plan(keys)
    doomed = {p for models in chosen.values() for i in models for p in i["remove"]}.union(*companions.values())
    links = db.all("SELECT files FROM shares WHERE expires_at IS NULL OR expires_at > ?", (time.time(),))
    # Each file on disk once, however many of its names are going.
    listed = {files[p]["inode"] if files[p]["links"] > 1 else p: files[p]["size"] for p in doomed}
    frees = _frees(doomed, files)
    return {
        "frees": frees,
        "stays": sum(listed.values()) - frees,
        "links": sum(not doomed.isdisjoint(json.loads(s["files"])) for s in links),
    }


def _remove(rel: str) -> None:
    path = config.MODELS_DIR / rel
    path.unlink(missing_ok=True)
    db.run("DELETE FROM files WHERE path = ?", (rel,))
    db.run("DELETE FROM gguf_cache WHERE path = ?", (rel,))
    for parent in path.parents:
        if parent == config.MODELS_DIR:
            break
        try:
            parent.rmdir()  # only removes empty folders
        except OSError:
            break


def delete(keys: list[str]) -> dict:
    """Delete models. Nothing happens if one cannot be chosen. One the NAS refuses does not stop the others."""
    chosen, companions, files = _plan(keys)
    removed, deleted, failed = set(), 0, []

    def remove(paths, name) -> bool:
        try:
            for rel in paths:
                _remove(rel)
                removed.add(rel)
            return True
        except OSError as e:
            reason = ("ModelVault may not delete files in this folder. Check its owner on the NAS against PUID and PGID."
                      if isinstance(e, PermissionError) else e.strerror or str(e))
            failed.append({"name": name, "error": reason})
            return False

    for folder, models in chosen.items():
        done = [i for i in models if remove(i["remove"], i["name"])]
        deleted += len(done)
        for i in done:
            checks.pop(i["key"], None)
        if len(done) == len(models):
            for rel in sorted(companions.get(folder, ())):
                remove([rel], rel.split("/")[-1])
    manager.library_changed.set()
    return {"deleted": deleted, "freed": _frees(removed, files), "failed": failed}


def start_check(key: str) -> None:
    """Hash the files again and compare with what Hugging Face published. Finds bit rot."""
    item = find(key)
    if not item["can_verify"]:
        raise HTTPException(422, "There is no checksum on record for this model because ModelVault did not download it.")
    paths = [f["path"] for f in item["files"]] + [f["path"] for c in item["companions"] for f in c["files"]]
    records = [r for p in paths if (r := db.one("SELECT path, size, sha256 FROM files WHERE path = ?", (p,))) and r["sha256"]]
    with _checks_lock:
        if (checks.get(key) or {}).get("status") == "running":
            return
        state = checks[key] = {"status": "running", "checked": 0, "total": sum(r["size"] for r in records), "bad": []}

    def work():
        def step(n):
            state["checked"] += n

        try:
            for r in records:
                if sha256_file(config.MODELS_DIR / r["path"], progress=step) == r["sha256"]:
                    db.run("UPDATE files SET verified_at = ? WHERE path = ?", (time.time(), r["path"]))
                else:
                    state["bad"].append(r["path"])
            state["status"] = "bad" if state["bad"] else "ok"
        except OSError as e:
            state.update(status="error", error=e.strerror or str(e))

    threading.Thread(target=work, daemon=True).start()


def updates(skipped: dict[str, str] | None = None) -> list[dict]:
    """Models whose files were replaced on Hugging Face since they were downloaded.

    With `skipped`, one repository that cannot be read does not end the check. It is noted there instead.
    """
    out, remote = [], {}
    in_a_row = 0
    for item in items():
        if not item["repo"] or item["downloading"]:
            continue
        repo = item["repo"]
        if repo not in remote:
            try:
                remote[repo] = hub.model(repo)
                in_a_row = 0
            except HTTPException as e:
                if e.status_code != 404:
                    in_a_row += 1
                    if skipped is None or e.status_code == 429 or in_a_row == 3:
                        raise  # asking about the rest would not go better
                    skipped[repo] = e.detail
                remote[repo] = None  # removed or renamed upstream: keep the local copy
        if not remote[repo]:
            continue
        latest_by_path = {
            f["path"]: f["sha256"] or f["blob"] for g in (*remote[repo]["variants"], *remote[repo]["companions"]) for f in g["files"]
        }
        records = [r for f in item["files"] if (r := db.one("SELECT remote_path, COALESCE(sha256, blob) AS hash FROM files WHERE path = ?", (f["path"],)))]
        if any(r["hash"] and (latest_by_path.get(r["remote_path"]) or r["hash"]) != r["hash"] for r in records):
            # Keep the table this model was downloaded with instead of switching to the default one.
            tables = {c["key"] for c in remote[repo]["companions"] if c["kind"] == "table"}
            used = [r["remote_path"] for r in records if r["remote_path"] in tables]
            defaults = [k for k in remote[repo]["default_companions"] if not used or k not in tables]
            latest = sorted(latest_by_path.get(r["remote_path"]) or "" for r in records)
            remote_key = quants.shard_info(records[0]["remote_path"])[0]
            if item["format"] != "gguf":
                remote_key = item["key"].removeprefix(repo + "/")
                if not any(v["key"] == remote_key for v in remote[repo]["variants"]):
                    continue  # split up differently now, so it cannot be replaced file by file
            out.append(
                {"key": item["key"], "repo": repo, "name": " ".join(filter(None, (repo.split("/")[1], item["label"]))),
                 "version": hashlib.sha256("".join(latest).encode()).hexdigest()[:16], "remote_key": remote_key,
                 "companions": defaults + used}
            )
    return out


def storage() -> dict:
    disk = shutil.disk_usage(config.MODELS_DIR)
    # Quants that share a table hold hard links to one file, which takes its space only once.
    sizes = {f["inode"] if f["links"] > 1 else f["path"]: f["size"] for files in _scan().values() for f in files}
    return {
        "total": disk.total,
        "free": disk.free,
        "models": sum(sizes.values()),
        "path": str(config.MODELS_DIR),
        "writable": os.access(config.MODELS_DIR, os.W_OK),
    }
