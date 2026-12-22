"""Looks for newer versions of the models in the library, on demand and on a schedule."""

import json
import logging
import threading
import time

from fastapi import HTTPException

from . import alerts, db, library

log = logging.getLogger("modelvault.watch")

EVERY = {"day": 86400, "week": 7 * 86400, "never": None}
FIRST = 60  # seconds after the start, so the network has time to come up
POLL = 300
RETRY = 3600

_lock = threading.Lock()
_stop = threading.Event()  # a new one for every start
_failed: dict | None = None  # {"at", "message"} of the last scheduled check, when it failed


def _state() -> dict:
    row = db.one("SELECT value FROM settings WHERE key = 'update_check'")
    # told: the version of each model an alert was already sent for, so nobody hears about it twice.
    return {"every": "day", "checked_at": None, "found": [], "told": {}, **(json.loads(row["value"]) if row else {})}


def _save(**changes) -> None:
    db.set_setting("update_check", {**_state(), **changes})


def set_every(every: str) -> None:
    global _failed
    with _lock:
        _save(every=every)
        _failed = None


def status() -> dict:
    s = _state()
    return {"every": s["every"], "checked_at": s["checked_at"], "error": _failed}


def check() -> list[dict]:
    """The check behind the button in the library. Reports any problem right away."""
    with _lock:
        started = time.time()
        found = library.updates()
        _save(checked_at=started, found=found)
        return found


def latest() -> dict:
    """What the last check found, without models that were deleted or downloaded again since."""
    s = _state()
    here = {}
    if s["found"]:
        here = {i["key"]: i for i in library.items() if not i["downloading"] and i["added_at"] < s["checked_at"]}
    return {"checked_at": s["checked_at"], "updates": [u for u in s["found"] if u["key"] in here]}


def scheduled_check() -> None:
    global _failed
    with _lock:
        started, skipped = time.time(), {}
        try:
            found = library.updates(skipped)
        except HTTPException as e:
            _failed = {"at": started, "message": e.detail}
            log.warning("could not look for newer models: %s", e.detail)
            return
        s = _state()
        # What could not be checked this time keeps the answer it had.
        found += [u for u in s["found"] if u["repo"] in skipped]
        told = {u["key"]: s["told"][u["key"]] for u in found if u["key"] in s["told"]}
        setup = alerts.load()
        if setup["channels"] and setup["events"]["updates"]:
            if fresh := [u for u in found if told.get(u["key"]) != u["version"]]:
                alerts.updates_found([u["name"] for u in fresh])
                told.update({u["key"]: u["version"] for u in fresh})
        _save(checked_at=started, found=found, told=told)
        _failed = {"at": started, "message": next(iter(skipped.values()))} if skipped else None


def due(now: float) -> bool:
    s = _state()
    interval, last = EVERY[s["every"]], s["checked_at"] or 0
    if interval is None:
        return False
    if _failed and _failed["at"] > last:
        return now - _failed["at"] >= RETRY
    return now - last >= interval


def _work(stop: threading.Event) -> None:
    wait = FIRST
    while not stop.wait(wait):
        wait = POLL
        try:
            if due(time.time()):
                scheduled_check()
        except Exception:
            log.exception("update check")


def start() -> None:
    global _failed, _stop
    _failed, _stop = None, threading.Event()
    threading.Thread(target=_work, args=(_stop,), name="updates", daemon=True).start()


def shutdown() -> None:
    _stop.set()
