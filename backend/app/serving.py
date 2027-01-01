"""Keeps a list of the library up to date for llama-swap and for llama.cpp's multi-model server.

Each program reads its own file from a folder on the models volume, which both already have mounted.
Nobody has to edit it: a finished download is added, a deleted model is taken out.
"""

import json
import logging
import os
import re
import shlex
import threading
import time

import httpx2
from fastapi import HTTPException

from . import alerts, config, db, library, quants
from .downloader import manager

log = logging.getLogger("modelvault.serving")

FOLDER = "modelvault-config"  # llama-swap reads every .yaml in it, so nothing else belongs in there
FILES = {"llama-swap": "llama-swap.yaml", "llama-cpp": "llama-cpp.ini"}
MARK = "# Written by ModelVault."
NOTE = f"{MARK} Changes you make here are overwritten.\n"
POLL = 300  # finds models that were copied in by hand
SETTLE = 120  # a file changed this recently may still be on its way
# What cannot be written in the program's format: `#` and `;` start a comment, `${` is a macro.
UNSAFE = {"llama-swap": ("${",), "llama-cpp": ("#", ";")}

_lock = threading.Lock()
_stop = threading.Event()  # a new one for every start
_thread: threading.Thread | None = None
_state: dict[str, dict] = {}  # how the last update of each file went


def load() -> dict[str, dict]:
    row = db.one("SELECT value FROM settings WHERE key = 'servers'")
    return json.loads(row["value"]) if row else {}


def _names() -> dict[str, str]:
    row = db.one("SELECT value FROM settings WHERE key = 'server_names'")
    return json.loads(row["value"]) if row else {}


# Settings ----------------------------------------------------------------------------------------


def save(name: str, given: dict) -> None:
    root = given["root"].strip().replace("\\", "/").rstrip("/")
    if not re.match(r"/|[A-Za-z]:/", root + "/"):
        raise HTTPException(422, "Enter the full path of the models folder, for example /models.")
    if not _writable(name, root):
        raise HTTPException(422, f"That path contains characters that {TITLES[name]} cannot read from a file.")
    chosen = {"root": root, "context": given["context"]}
    if name == "llama-swap":
        chosen["command"] = given["command"].strip() or "llama-server"
        try:
            words = shlex.split(chosen["command"])
        except ValueError:
            words = []
        if not words or words[0].startswith("#") or not chosen["command"].isprintable():
            raise HTTPException(422, "That command is not complete. Check its quotes, and keep it on one line.")
    else:
        chosen["url"] = given["url"].strip().rstrip("/").removesuffix("/v1")
        if chosen["url"]:
            alerts.web_address(chosen["url"])
    with _lock:
        db.set_setting("servers", {**load(), name: chosen})
        _state.pop(name, None)
    sync()


def remove(name: str) -> None:
    """Stop updating the file. It stays, because the program may refuse to start without it."""
    with _lock:
        db.set_setting("servers", {k: v for k, v in load().items() if k != name})
        _state.pop(name, None)


def view() -> dict:
    return {
        name: {**chosen, "file": f"{chosen['root']}/{FOLDER}/{FILES[name]}", "folder": f"{chosen['root']}/{FOLDER}",
               **{k: _state.get(name, {}).get(k) for k in ("models", "left_out", "changed_at", "error", "reload_error")}}
        for name, chosen in load().items()
    }


def served() -> dict[str, dict]:
    """By model key: the name to ask for, and the programs that list it."""
    names = _names()
    out: dict[str, dict] = {}
    for program in load():
        for key in _state.get(program, {}).get("keys", ()):
            out.setdefault(key, {"name": names[key], "by": []})["by"].append(TITLES[program])
    return out


# Choosing what to list ---------------------------------------------------------------------------

TITLES = {"llama-swap": "llama-swap", "llama-cpp": "llama.cpp"}


def _writable(program: str, text: str) -> bool:
    return text.isprintable() and not any(x in text for x in UNSAFE[program])


def _problem(item: dict) -> str | None:
    """Why llama-server could not load this model."""
    if not item["complete"]:
        return "parts are missing"
    if item["info"].get("error"):
        return "the file cannot be read as a model"
    if not item["info"].get("has_tokenizer"):
        return "it is not a language model"  # image generators come as GGUF too
    return None


def _ready(items: list[dict], listed: dict[str, str]) -> tuple[list[dict], list[dict]]:
    ready, left_out = [], []
    for i in items:
        if i["format"] != "gguf" or quants.companion_kind(i["key"]):
            continue
        if i["key"] not in listed:
            # New models wait for their last file. One that is being updated stays listed meanwhile.
            if i["downloading"] or (not i["repo"] and time.time() - i["added_at"] < SETTLE):
                continue
        if reason := _problem(i):
            if not i["downloading"]:
                left_out.append({"name": i["name"], "reason": reason})
        else:
            ready.append(i)
    return sorted(ready, key=lambda i: i["key"]), left_out


def _assign(items: list[dict], known: dict[str, str]) -> dict[str, str]:
    """A name for each model. Once given it does not change, because chat apps are set up with it."""
    names = {i["key"]: known[i["key"]] for i in items if i["key"] in known}
    taken = {n.lower() for n in names.values()} | {"default"}  # a section llama.cpp treats differently
    for i in sorted(items, key=lambda i: (i["added_at"], i["key"])):
        if i["key"] in names:
            continue
        plain = [re.sub(r"[^A-Za-z0-9._/-]+", "-", n).strip("-/") or "model"
                 for n in (i["name"], f"{i['folder'].split('/')[0]}/{i['name']}", i["key"].removesuffix(".gguf"))]
        name = next((n for n in plain if n.lower() not in taken), None)
        count = 2
        while name is None:
            if f"{plain[-1]}-{count}".lower() not in taken:
                name = f"{plain[-1]}-{count}"
            count += 1
        names[i["key"]] = name
        taken.add(name.lower())
    return names


def _paths(item: dict) -> dict[str, str]:
    """The files llama-server has to be given. It finds the other parts of a split model itself."""
    out = {"model": item["files"][0]["path"]}
    if vision := next((c for c in item["companions"] if c["kind"] == "vision"), None):
        out["mmproj"] = vision["files"][0]["path"]
    return out


def _purpose(item: dict) -> str | None:
    # llama-server answers embedding and reranking requests only when it is started for them.
    pooling = item["info"].get("pooling")
    return "reranking" if pooling == 4 else "embedding" if pooling else None


# Writing -----------------------------------------------------------------------------------------


def _llama_swap(chosen: dict, models: list[tuple[str, dict]]) -> str:
    # JSON strings are valid YAML, which saves a dependency.
    def text(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = [NOTE + "models:" + ("" if models else " {}")]
    for name, item in models:
        command = [chosen["command"], "--port ${PORT}"]
        command += [f"--{option} {shlex.quote(f'{chosen['root']}/{path}')}" for option, path in _paths(item).items()]
        if purpose := _purpose(item):
            command.append(f"--{purpose}")
        elif chosen["context"]:
            command.append(f"--ctx-size {chosen['context']}")
        lines += [f"  {text(name)}:", f"    cmd: {text(' '.join(command))}"]
    return "\n".join(lines) + "\n"


def _llama_cpp(chosen: dict, models: list[tuple[str, dict]]) -> str:
    lines = [NOTE + "version = 1"]
    for name, item in models:
        lines += ["", f"[{name}]"] + [f"{option} = {chosen['root']}/{path}" for option, path in _paths(item).items()]
        if purpose := _purpose(item):
            lines.append(f"{purpose} = true")
        elif chosen["context"]:
            lines.append(f"ctx-size = {chosen['context']}")
    return "\n".join(lines) + "\n"


WRITE = {"llama-swap": _llama_swap, "llama-cpp": _llama_cpp}


def _put(program: str, content: str) -> bool:
    """Write the file if it would change. llama-swap restarts its models whenever it does."""
    path = config.MODELS_DIR / FOLDER / FILES[program]
    try:
        old = path.read_text("utf-8", "replace")
    except FileNotFoundError:
        old = ""
    if old == content:
        return False
    if old and not old.startswith(MARK):
        raise FileExistsError(f"{FOLDER}/{FILES[program]} was not written by ModelVault, so it was left alone. Rename it to continue.")
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, "utf-8")
    tmp.replace(path)
    return True


def _reload(url: str, names: set[str]) -> str | None:
    """Ask llama.cpp to read its file again. Returns what went wrong."""
    try:
        r = httpx2.get(f"{url}/models", params={"reload": "1"}, timeout=httpx2.Timeout(30, connect=5))
    except httpx2.HTTPError as e:
        return f"Could not reach llama.cpp ({type(e).__name__})."
    try:
        listed = {m["id"] for m in r.json()["data"]}
    except (ValueError, KeyError, TypeError):
        return f"This address did not answer like llama.cpp's server ({r.status_code})."
    return None if names <= listed else "llama.cpp answered, but it does not use this file yet."


def sync() -> None:
    """Bring every file in line with the library."""
    with _lock:
        programs = load()
        if not programs:
            return
        try:
            # Without this folder the volume is probably not mounted, and the library only looks empty.
            if not (config.MODELS_DIR / ".modelvault").is_dir():
                raise FileNotFoundError("The models folder is not available right now.")
            known = _names()
            ready, left_out = _ready(library.items(), known)
            names = _assign(ready, known)
            if names != known:
                db.set_setting("server_names", names)
        except OSError as e:
            for program in programs:
                _state[program] = {**_state.get(program, {}), "error": str(e)}
            return
        for program, chosen in programs.items():
            _state[program] = _update(program, chosen, ready, names, left_out)


def _update(program: str, chosen: dict, ready: list[dict], names: dict[str, str], left_out: list[dict]) -> dict:
    before = _state.get(program, {})
    models = [i for i in ready if all(_writable(program, p) for p in _paths(i).values())]
    unsafe = [{"name": i["name"], "reason": "its file name has characters that do not work there"} for i in ready if i not in models]
    now = {"models": len(models), "keys": [i["key"] for i in models], "left_out": left_out + unsafe, "error": None,
           "reload_error": before.get("reload_error"), "changed_at": before.get("changed_at")}
    try:
        changed = _put(program, WRITE[program](chosen, [(names[i["key"]], i) for i in models]))
        now["changed_at"] = time.time() if changed else before.get("changed_at") or _written_at(program)
    except OSError as e:
        log.warning("could not write the list for %s: %s", program, e)
        reason = "ModelVault may not write to the models folder. Check PUID and PGID." if isinstance(e, PermissionError) else e.strerror or str(e)
        return {**before, "error": reason}
    # Also asked again after a failure, and once after a start because nobody knows how the last time went.
    if chosen.get("url") and (changed or not before or before.get("reload_error")):
        now["reload_error"] = _reload(chosen["url"], {names[k] for k in now["keys"]})
    return now


def _written_at(program: str) -> float:
    return os.stat(config.MODELS_DIR / FOLDER / FILES[program]).st_mtime


# Keeping up --------------------------------------------------------------------------------------


def _work(stop: threading.Event) -> None:
    while not stop.is_set():
        manager.library_changed.clear()
        try:
            sync()
        except Exception:
            log.exception("model list")
        manager.library_changed.wait(POLL)


def start() -> None:
    global _stop, _thread
    _state.clear()
    _stop = threading.Event()
    _thread = threading.Thread(target=_work, args=(_stop,), name="serving", daemon=True)
    _thread.start()


def shutdown() -> None:
    _stop.set()
    manager.library_changed.set()
    if _thread:
        _thread.join(5)
