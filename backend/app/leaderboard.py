"""The ranked list behind the leaderboard, which of its models have a GGUF repository, and in what sizes.

Artificial Analysis does not say what can be downloaded, so each model is looked up on Hugging Face.
That happens in the background, best models first and slowly enough to stay under the rate limit. The
answers are kept on disk. It only starts when someone opens the leaderboard.
"""

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException

from . import config, hub, scores

log = logging.getLogger(__name__)

FOUND_AGE = 7 * 86400
MISSING_AGE = 86400  # GGUF versions often appear within days of a release
FAST = 40  # looked up without pausing, so the first chart has its links quickly
BATCH = 8
PAUSE = 12.0  # seconds between later batches. Hugging Face allows 500 requests in 5 minutes without a token.
RETRY = 600

_scan_lock = threading.Lock()
_retry_at = 0.0

# Makers whose Hugging Face organization cannot be told from their name. Only used for logos.
LOGOS = {"xai": "xai-org", "liquidai": "LiquidAI"}


def logo_org(creator: str) -> str:
    plain = scores._plain(creator)
    return LOGOS.get(plain) or scores.ORGS.get(plain, [plain])[0]


def _id(group: dict) -> str:
    """Stays the same when scores, ranks or tested settings change, so a saved chart keeps working."""
    return f"{scores._plain(group['creator'])}/{' '.join(group['key'])}"


def _file():
    return config.DATA_DIR / "leaderboard.json"


def _read() -> dict:
    try:
        saved = json.loads(_file().read_text())
        # An entry without quants was saved before ModelVault looked at sizes, so it is looked up again.
        return {k: e for k, e in saved.items() if not e["repo"] or "quants" in e}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return {}


def _due(index: dict, known: dict) -> list[dict]:
    """Models never looked up come first, then the ones whose answer is old or lacks the context memory. Both best first."""
    now = time.time()
    new, old = [], []
    for g in index["ranked"]:
        entry = known.get(_id(g))
        if not entry:
            new.append(g)
        elif entry["repo"] and "memory" not in entry or now - entry["at"] > (FOUND_AGE if entry["repo"] else MISSING_AGE):
            old.append(g)
    return new + old


def _sizes(repo: str) -> dict:
    """What decides whether a model fits: its usable quants, smallest first, the projector loaded next to them, and its context."""
    try:
        m = hub.read_model(repo)
    except HTTPException as e:
        if e.status_code != 404:
            raise
        return {"quants": [], "projector": 0, "memory": None, "context_length": None}  # listed, but not open to this token
    return {
        "quants": [{"quant": v["quant"], "bits": v["bits"], "size": v["size"]}
                   for v in m["variants"] if v["complete"] and v["bits"] and v["bits"] <= 8],
        "projector": sum(c["size"] for c in m["companions"] if c["kind"] == "vision" and c["key"] in m["default_companions"]),
        "memory": hub.context_memory(m),
        "context_length": m["context_length"],
    }


def _scan(index: dict, file) -> None:
    global _retry_at

    def look(group: dict) -> tuple[str, dict]:
        found = scores.top_repo(index, group, best_run=True)
        sizes = _sizes(found["id"]) if found else {}
        return _id(group), {"repo": found["id"] if found else None, "at": time.time(), **sizes}

    try:
        known = _read()  # again, because an earlier scan may have just finished
        due = _due(index, known)
        with ThreadPoolExecutor(4) as pool:
            for at in range(0, len(due), BATCH):
                if at >= FAST:
                    time.sleep(PAUSE)
                known.update(pool.map(look, due[at : at + BATCH]))
                part = file.with_suffix(".part")
                part.write_text(json.dumps(known))
                os.replace(part, file)
    except HTTPException as e:
        _retry_at = time.time() + RETRY
        log.warning("Looking up leaderboard models stopped for now: %s", e.detail)
    except Exception:
        _retry_at = time.time() + RETRY
        log.exception("Looking up leaderboard models failed")
    finally:
        _scan_lock.release()


def view() -> dict:
    status = scores.status()
    index = scores._load() if status["enabled"] else None
    if not index:
        return {**status, "models": [], "unchecked": 0, "checking": False}
    known = _read()
    due = _due(index, known)
    if due and time.time() >= _retry_at and _scan_lock.acquire(blocking=False):
        threading.Thread(target=_scan, args=(index, _file()), daemon=True, name="leaderboard").start()

    models = []
    for g in index["ranked"]:
        top = g["runs"][0]
        entry = known.get(_id(g)) or {}
        models.append({
            "id": _id(g),
            "name": g["name"],
            "creator": g["creator"],
            "logo_org": logo_org(g["creator"]),
            "rank": g["rank"],
            "score": top["score"],
            "coding": top["coding"],
            "agentic": top["agentic"],
            "setting": top["setting"],
            "slug": top["slug"],
            "others": [{"setting": r["setting"], "score": r["score"]} for r in g["runs"][1:]],
            "repo": entry.get("repo"),
            "quants": entry.get("quants", []),
            "projector": entry.get("projector", 0),
            "memory": entry.get("memory"),
            "context_length": entry.get("context_length"),
        })
    # Only models without any answer count. Refreshing old answers is nothing to wait for.
    unchecked = sum(_id(g) not in known for g in due)
    return {**status, "models": models, "unchecked": unchecked, "checking": bool(unchecked) and _scan_lock.locked()}
