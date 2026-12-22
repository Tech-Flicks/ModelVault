"""What is on the volume. The folder is the source of truth, the database only adds detail.

Models copied in by hand or by another tool therefore show up too.
"""

import hashlib
import json
import os
import shutil
import threading
import time

from fastapi import HTTPException

from . import config, db, gguf, hub, quants
from .downloader import manager, sha256_file

SKIP_DIRS = {"@eaDir", "#recycle", "#snapshot", "lost+found", "$RECYCLE.BIN"}

checks: dict[str, dict] = {}  # running and finished integrity checks, by model key
_checks_lock = threading.Lock()


def _scan() -> dict[str, list[dict]]:
    """GGUF files by model folder, as paths relative to the volume."""
    folders: dict[str, list[dict]] = {}
    for root, dirs, names in os.walk(config.MODELS_DIR):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
        for name in names:
            if not name.lower().endswith(".gguf") or name.startswith("."):
                continue
            full = os.path.join(root, name)
            try:
                st = os.stat(full, follow_symlinks=False)
            except OSError:
                continue
            if not os.path.isfile(full) or os.path.islink(full):
                continue
            rel = os.path.relpath(full, config.MODELS_DIR).replace(os.sep, "/")
            parts = rel.split("/")
            folder = "/".join(parts[:2] if len(parts) > 2 else parts[:-1])
            folders.setdefault(folder, []).append({"path": rel, "size": st.st_size, "mtime": st.st_mtime,
                                                   "inode": (st.st_dev, st.st_ino), "links": st.st_nlink})
    return folders


def _header(f: dict, cache: dict) -> dict:
    hit = cache.get(f["path"])
    if hit and hit["size"] == f["size"] and hit["mtime"] == f["mtime"]:
        return json.loads(hit["info"])
    try:
        info = gguf.read(config.MODELS_DIR / f["path"])
    except (gguf.GGUFError, OSError) as e:
        info = {"error": str(e)}
    db.run("INSERT OR REPLACE INTO gguf_cache VALUES (?, ?, ?, ?)", (f["path"], f["size"], f["mtime"], json.dumps(info)))
    return info


def items() -> list[dict]:
    known = {r["path"]: r for r in db.all("SELECT * FROM files")}
    cache = {r["path"]: r for r in db.all("SELECT * FROM gguf_cache")}
    busy = manager.busy_paths()
    out = []
    for folder, files in _scan().items():
        variants, companions = quants.group(files)
        for v in variants:
            first = v["files"][0]
            rec = known.get(first["path"])
            header = _header(first, cache)
            looks_like_repo = folder.count("/") == 1 and hub.REPO.match(folder)
            out.append(
                {
                    "key": v["key"],
                    "folder": folder,
                    "name": v["name"],
                    "repo": rec["repo"] if rec else None,
                    "repo_guess": folder if looks_like_repo else None,
                    "logo_org": rec["logo_org"] if rec else folder.split("/")[0] if looks_like_repo else None,
                    "quant": v["quant"],
                    "size": v["size"],
                    # A table shared with another quant stays on disk until the last one is deleted.
                    "frees": sum(f["size"] for f in v["files"] if f["links"] == 1),
                    "files": [{"path": f["path"], "size": f["size"]} for f in v["files"]],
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
                    "info": header,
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


def delete(key: str) -> None:
    everything = items()
    item = next((i for i in everything if i["key"] == key), None)
    if not item:
        raise HTTPException(404, "That model is no longer in the models folder.")
    if item["downloading"]:
        raise HTTPException(409, "This model is still downloading. Cancel the download first.")
    doomed = [f["path"] for f in item["files"]]
    siblings = [i for i in everything if i["folder"] == item["folder"] and i["key"] != key]
    in_use = any(p.startswith(item["folder"] + "/") for p in manager.busy_paths())
    if not siblings and not in_use:
        doomed += [f["path"] for c in item["companions"] for f in c["files"]]
    for rel in doomed:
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
    checks.pop(key, None)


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
            f["path"]: f["sha256"] for g in (*remote[repo]["variants"], *remote[repo]["companions"]) for f in g["files"]
        }
        records = [r for f in item["files"] if (r := db.one("SELECT remote_path, sha256 FROM files WHERE path = ?", (f["path"],)))]
        if any(r["sha256"] and latest_by_path.get(r["remote_path"], r["sha256"]) != r["sha256"] for r in records):
            # Keep the table this model was downloaded with instead of switching to the default one.
            tables = {c["key"] for c in remote[repo]["companions"] if c["kind"] == "table"}
            used = [r["remote_path"] for r in records if r["remote_path"] in tables]
            defaults = [k for k in remote[repo]["default_companions"] if not used or k not in tables]
            latest = sorted(latest_by_path.get(r["remote_path"]) or "" for r in records)
            out.append(
                {"key": item["key"], "repo": repo, "name": " ".join(filter(None, (repo.split("/")[1], item["quant"]))),
                 "version": hashlib.sha256("".join(latest).encode()).hexdigest()[:16], "remote_key": quants.shard_info(records[0]["remote_path"])[0],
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
