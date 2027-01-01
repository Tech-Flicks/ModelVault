"""Users, sessions and the login rate limit."""

import hashlib
import json
import secrets
import threading
import time

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request, Response

from . import config, db

COOKIE = "mv_session"
_hasher = PasswordHasher()
_DUMMY_HASH = _hasher.hash(secrets.token_hex(16))


class RateLimit:
    """Allow `limit` failures per key in `window` seconds."""

    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self.failures: dict[str, list[float]] = {}
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.time()
        with self.lock:
            recent = [t for t in self.failures.get(key, []) if t > now - self.window]
            if recent:
                self.failures[key] = recent
            else:
                self.failures.pop(key, None)
            if len(recent) >= self.limit:
                raise HTTPException(429, "Too many failed attempts. Wait a few minutes and try again.")

    def fail(self, key: str) -> None:
        with self.lock:
            self.failures.setdefault(key, []).append(time.time())

    def clear(self, key: str) -> None:
        with self.lock:
            self.failures.pop(key, None)


login_limit = RateLimit(8, 300)


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "?"


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def check_password(stored: str | None, password: str) -> bool:
    # Hash even when there is no such user, so timing does not reveal which names exist.
    try:
        return _hasher.verify(stored or _DUMMY_HASH, password) and stored is not None
    except (VerificationError, InvalidHashError):
        return False


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(username: str, password: str, role: str) -> int:
    username = username.strip()
    if not 1 <= len(username) <= 64:
        raise HTTPException(422, "Choose a username between 1 and 64 characters.")
    if len(password) < 8:
        raise HTTPException(422, "Use a password with at least 8 characters.")
    if db.one("SELECT 1 FROM users WHERE username = ?", (username,)):
        raise HTTPException(409, f"There is already a user called {username}.")
    return db.run(
        "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
        (username, hash_password(password), role, time.time()),
    ).lastrowid


def bootstrap_admin() -> None:
    if config.ADMIN_USERNAME and config.ADMIN_PASSWORD and needs_setup():
        create_user(config.ADMIN_USERNAME, config.ADMIN_PASSWORD, "admin")


def needs_setup() -> bool:
    return db.one("SELECT 1 FROM users LIMIT 1") is None


def start_session(user_id: int, request: Request, response: Response) -> None:
    token = secrets.token_urlsafe(32)
    max_age = config.SESSION_DAYS * 86400
    db.run("INSERT INTO sessions VALUES (?, ?, ?)", (digest(token), user_id, time.time() + max_age))
    response.set_cookie(
        COOKIE, token, max_age=max_age, httponly=True, samesite="lax", secure=request.url.scheme == "https"
    )


def end_session(request: Request, response: Response) -> None:
    db.run("DELETE FROM sessions WHERE token_hash = ?", (digest(request.cookies.get(COOKIE, "")),))
    response.delete_cookie(COOKIE)


def end_other_sessions(user_id: int, request: Request | None = None) -> None:
    keep = digest(request.cookies.get(COOKIE, "")) if request else ""
    db.run("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, keep))


KEY_PREFIX = "mv_"


def is_key(authorization: str) -> bool:
    """Only our own API keys count. A reverse proxy may add a token of its own to every request."""
    scheme, _, token = authorization.partition(" ")
    return scheme.lower() == "bearer" and token.strip().startswith(KEY_PREFIX)


def current_user(request: Request) -> dict:
    """Someone signed in to the app. The routes that also take an API key ask for keys.reader instead."""
    if is_key(request.headers.get("authorization", "")):
        raise HTTPException(403, "API keys cannot do this. Sign in to the app instead.")
    token = request.cookies.get(COOKIE)
    user = token and db.one(
        "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at > ?",
        (digest(token), time.time()),
    )
    if not user:
        raise HTTPException(401, "Sign in to continue.")
    return user


def admin_user(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(403, "Only an admin can do this.")
    return user


def public_user(user: dict) -> dict:
    return {
        "id": user["id"],
        "username": user["username"],
        "role": user["role"],
        "prefs": json.loads(user["prefs"]),
        "created_at": user["created_at"],
    }
