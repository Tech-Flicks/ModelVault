"""SQLite storage. One connection per thread, WAL mode, plain SQL."""

import json
import sqlite3
import threading
import time
from contextlib import contextmanager

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'member')),
    prefs TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    repo TEXT NOT NULL,
    revision TEXT NOT NULL,
    label TEXT NOT NULL,
    logo_org TEXT,
    files TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    total_bytes INTEGER NOT NULL,
    done_bytes INTEGER NOT NULL DEFAULT 0,
    engine TEXT,
    username TEXT,
    created_at REAL NOT NULL,
    finished_at REAL,
    start_at REAL
);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    remote_path TEXT NOT NULL,
    revision TEXT NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT,
    logo_org TEXT,
    downloaded_at REAL NOT NULL,
    verified_at REAL,
    blob TEXT
);
CREATE TABLE IF NOT EXISTS gguf_cache (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    info TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shares (
    id INTEGER PRIMARY KEY,
    token TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    logo_org TEXT,
    files TEXT NOT NULL,
    password_hash TEXT,
    expires_at REAL,
    downloads INTEGER NOT NULL DEFAULT 0,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    hint TEXT NOT NULL,
    can_download INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL,
    last_used_at REAL
);
"""

DEFAULT_SETTINGS = {
    "hf_token": "",
    "aa_api_key": "",
    "engine": "auto",  # auto: Xet with HTTP fallback. http: parallel range requests only.
    "max_active": 2,
    "connections": 8,
    "speed_limit_mbps": 0,  # megabytes per second, 0 = unlimited
}

_local = threading.local()


def connect() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    path = str(config.DATA_DIR / "modelvault.db")
    if conn is None or _local.path != path:
        conn = sqlite3.connect(path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn, _local.path = conn, path
    return conn


@contextmanager
def transaction():
    conn = connect()
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def init() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    connect().executescript(SCHEMA)
    if not any(c["name"] == "start_at" for c in all("PRAGMA table_info(jobs)")):  # made before 0.3.0
        run("ALTER TABLE jobs ADD COLUMN start_at REAL")
    if not any(c["name"] == "blob" for c in all("PRAGMA table_info(files)")):  # made before safetensors support
        run("ALTER TABLE files ADD COLUMN blob TEXT")
    # The database holds password hashes, the Hugging Face token, the Artificial Analysis key and alert webhooks.
    (config.DATA_DIR / "modelvault.db").chmod(0o600)
    connect().execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))


def one(sql: str, args=()) -> dict | None:
    row = connect().execute(sql, args).fetchone()
    return dict(row) if row else None


def all(sql: str, args=()) -> list[dict]:
    return [dict(r) for r in connect().execute(sql, args).fetchall()]


def run(sql: str, args=()) -> sqlite3.Cursor:
    return connect().execute(sql, args)


def get_settings() -> dict:
    out = dict(DEFAULT_SETTINGS)
    for row in all("SELECT key, value FROM settings"):
        if row["key"] in out:
            out[row["key"]] = json.loads(row["value"])
    return out


def set_setting(key: str, value) -> None:
    run(
        "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, json.dumps(value)),
    )


def hf_token() -> str | None:
    """The token saved in Settings wins over the one in the environment."""
    return get_settings()["hf_token"] or config.HF_TOKEN or None
