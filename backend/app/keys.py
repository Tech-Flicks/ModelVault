"""API keys, so scripts and AI agents can use ModelVault without a password.

A key only works on the routes that ask for `reader` or `downloader`. Every other route refuses it, so a
new route is closed to keys until someone opens it on purpose.
"""

import secrets
import time

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPBearer

from . import auth, db

MOST = 50  # per person
SEEN_EVERY = 60  # seconds between notes of when a key was last used

_bearer = HTTPBearer(auto_error=False, description="An API key from Settings > API keys.")


def _user_of(authorization: str) -> dict:
    """Whoever made the key, with the key's own name and access next to it."""
    now = time.time()
    user = db.one(
        "SELECT u.*, k.id AS key_id, k.name AS key_name, k.can_download, k.last_used_at FROM api_keys k"
        " JOIN users u ON u.id = k.user_id WHERE k.token_hash = ? AND (k.expires_at IS NULL OR k.expires_at > ?)",
        (auth.digest(authorization.partition(" ")[2].strip()), now),
    )
    if not user:
        raise HTTPException(401, "This API key is wrong, expired or was deleted.", {"WWW-Authenticate": "Bearer"})
    if now - (user["last_used_at"] or 0) > SEEN_EVERY:
        db.run("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (now, user["key_id"]))
    return user


def reader(request: Request, _=Depends(_bearer)) -> dict:
    """Someone signed in, or any API key."""
    authorization = request.headers.get("authorization", "")
    return _user_of(authorization) if auth.is_key(authorization) else auth.current_user(request)


def downloader(user: dict = Depends(reader)) -> dict:
    """Someone signed in, or an API key that may change the download queue."""
    if "key_id" in user and not user["can_download"]:
        raise HTTPException(403, "This API key can only search. Create one that can also download.")
    return user


# Managing them -----------------------------------------------------------------------------------


def create(user: dict, name: str, can_download: bool, days: float | None) -> dict:
    name = name.strip()
    if not name:
        raise HTTPException(422, "Give the key a name, so you can tell later what uses it.")
    if db.one("SELECT COUNT(*) AS n FROM api_keys WHERE user_id = ?", (user["id"],))["n"] >= MOST:
        raise HTTPException(409, f"You already have {MOST} keys. Delete one you no longer use.")
    token, now = auth.KEY_PREFIX + secrets.token_urlsafe(32), time.time()
    key_id = db.run(
        "INSERT INTO api_keys (user_id, name, token_hash, hint, can_download, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (user["id"], name, auth.digest(token), token[-4:], can_download, now, now + days * 86400 if days else None),
    ).lastrowid
    return {"id": key_id, "key": token}  # the only time it is shown


def list_for(user: dict) -> list[dict]:
    rows = db.all(
        "SELECT k.id, k.name, k.hint, k.can_download, k.created_at, k.expires_at, k.last_used_at, u.username FROM api_keys k"
        " JOIN users u ON u.id = k.user_id WHERE ? OR k.user_id = ? ORDER BY k.id DESC",
        (user["role"] == "admin", user["id"]),
    )
    now = time.time()
    return [
        {**r, "can_download": bool(r["can_download"]), "expired": bool(r["expires_at"] and r["expires_at"] <= now)} for r in rows
    ]


def delete(user: dict, key_id: int) -> None:
    cur = db.run("DELETE FROM api_keys WHERE id = ? AND (? OR user_id = ?)", (key_id, user["role"] == "admin", user["id"]))
    if not cur.rowcount:
        raise HTTPException(404, "That key no longer exists.")
