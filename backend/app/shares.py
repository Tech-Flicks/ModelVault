"""Links that let someone without an account download chosen files."""

import base64
import binascii
import hashlib
import hmac
import json
import os
import secrets
import time

from fastapi import HTTPException, Request, Response

from . import auth, config, db, library

unlock_limit = auth.RateLimit(10, 300)


def create(user: dict, key: str, password: str | None, days: float | None) -> dict:
    item = library.find(key)
    if item["downloading"] or not item["complete"]:
        raise HTTPException(409, "This model is not complete yet, so it cannot be shared.")
    files = [f["path"] for f in item["files"]] + [f["path"] for c in item["companions"] for f in c["files"]]
    token = secrets.token_urlsafe(12)
    db.run(
        "INSERT INTO shares (token, title, logo_org, files, password_hash, expires_at, user_id, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (token, item["name"], item["logo_org"], json.dumps(files), auth.hash_password(password) if password else None,
         time.time() + days * 86400 if days else None, user["id"], time.time()),
    )
    return _view(db.one("SELECT * FROM shares WHERE token = ?", (token,)), user["username"])


def _view(s: dict, username: str) -> dict:
    return {
        "id": s["id"],
        "token": s["token"],
        "title": s["title"],
        "logo_org": s["logo_org"],
        "files": len(json.loads(s["files"])),
        "size": sum(f["size"] for f in _files(s)),
        "protected": bool(s["password_hash"]),
        "expires_at": s["expires_at"],
        "expired": bool(s["expires_at"] and s["expires_at"] < time.time()),
        "downloads": s["downloads"],
        "username": username,
        "created_at": s["created_at"],
        "url": f"{config.PUBLIC_URL}/s/{s['token']}" if config.PUBLIC_URL else None,
    }


def list_for(user: dict) -> list[dict]:
    rows = db.all(
        "SELECT s.*, u.username FROM shares s JOIN users u ON u.id = s.user_id WHERE ? OR s.user_id = ? ORDER BY s.id DESC",
        (user["role"] == "admin", user["id"]),
    )
    return [_view(r, r["username"]) for r in rows]


def delete(user: dict, share_id: int) -> None:
    cur = db.run("DELETE FROM shares WHERE id = ? AND (? OR user_id = ?)", (share_id, user["role"] == "admin", user["id"]))
    if not cur.rowcount:
        raise HTTPException(404, "That link no longer exists.")


# The public side ---------------------------------------------------------------------------------


def _open(token: str) -> dict:
    s = db.one("SELECT * FROM shares WHERE token = ?", (token,))
    if not s or (s["expires_at"] and s["expires_at"] < time.time()):
        raise HTTPException(404, "This link has expired or was removed. Ask the person who sent it for a new one.")
    return s


def _files(s: dict) -> list[dict]:
    out, paths = [], json.loads(s["files"])
    # Files of a pipeline have the same names in different folders, and need those folders to work.
    folder = os.path.commonpath([os.path.dirname(p) for p in paths]) if paths else ""
    for rel in paths:
        path = config.MODELS_DIR / rel
        if path.is_file():
            out.append({"name": rel.removeprefix(folder).lstrip("/"), "path": rel, "size": path.stat().st_size})
    return out


def _pass(s: dict) -> str:
    return hashlib.sha256(f"{s['token']}:{s['password_hash']}".encode()).hexdigest()


def _cookie(s: dict) -> str:
    return f"mv_share_{s['id']}"


def _try_password(s: dict, request: Request, password: str) -> bool:
    key = f"{s['id']}:{auth.client_ip(request)}"
    unlock_limit.check(key)
    if auth.check_password(s["password_hash"], password):
        unlock_limit.clear(key)
        return True
    unlock_limit.fail(key)
    return False


def _unlocked(s: dict, request: Request) -> bool:
    if not s["password_hash"]:
        return True
    if hmac.compare_digest(request.cookies.get(_cookie(s), ""), _pass(s)):
        return True
    # `curl -u :password` and download managers.
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            password = base64.b64decode(value, validate=True).decode().partition(":")[2]
        except (binascii.Error, UnicodeDecodeError):
            return False
        return _try_password(s, request, password)
    return False


def public_view(token: str, request: Request) -> dict:
    s = _open(token)
    open_ = _unlocked(s, request)
    out = {"title": s["title"], "has_logo": bool(s["logo_org"]), "locked": not open_, "expires_at": s["expires_at"]}
    if open_:
        out["protected"] = bool(s["password_hash"])
        out["files"] = _files(s)
    return out


def unlock(token: str, password: str, request: Request, response: Response) -> None:
    s = _open(token)
    if s["password_hash"] and not _try_password(s, request, password):
        raise HTTPException(403, "That password is not right.")
    response.set_cookie(_cookie(s), _pass(s), httponly=True, samesite="lax", secure=request.url.scheme == "https", max_age=86400)


def logo_org(token: str) -> str | None:
    return _open(token)["logo_org"]


def file(token: str, rel: str, request: Request):
    """The path on disk for one shared file."""
    s = _open(token)
    if not _unlocked(s, request):
        raise HTTPException(401, "This link needs a password.", {"WWW-Authenticate": 'Basic realm="ModelVault share"'})
    if rel not in json.loads(s["files"]) or not (config.MODELS_DIR / rel).is_file():
        raise HTTPException(404, "This file is no longer available.")
    # Download managers split a file into ranges. Only the one with the first byte counts.
    wanted = request.headers.get("range", "bytes=0-").replace(" ", "")
    if request.method == "GET" and wanted.startswith("bytes=0-"):
        db.run("UPDATE shares SET downloads = downloads + 1 WHERE id = ?", (s["id"],))
    return config.MODELS_DIR / rel
