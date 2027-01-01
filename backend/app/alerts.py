"""Messages to Discord, ntfy and Unraid when something happened that is worth knowing.

Sending happens on its own thread. A download never waits for a message, and never fails because of one.
"""

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import NamedTuple
from urllib.parse import SplitResult, urlsplit

import httpx2
from fastapi import HTTPException

from . import config, db

log = logging.getLogger("modelvault.alerts")

EVENTS = ("finished", "failed", "updates")
RETRY_AFTER = (10, 60, 300, 1800, 7200)  # seconds; an outage that stops a download often stops its alert too
MAX_WAITING = 200

DISCORD = re.compile(r"https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api/(?:v\d+/)?webhooks/\d+/[\w-]+(?:\?thread_id=\d+)?")
TOPIC = re.compile(r"[-\w]{1,64}", re.ASCII)
ICON = "https://raw.githubusercontent.com/Tech-Flicks/ModelVault/main/frontend/public/icon.png"
_settings_lock = threading.Lock()
CREATE = "mutation Alert($input: NotificationData!) { createNotification(input: $input) { id } }"


class Alert(NamedTuple):
    event: str  # one of EVENTS, or "test"
    title: str
    text: str
    page: str = ""  # where in ModelVault to look, used when PUBLIC_URL is set


class AlertError(Exception):
    """A message was not delivered. The text is shown in Settings, so it must not contain secrets."""

    def __init__(self, message: str, retry: bool = False, wait: float = 0):
        super().__init__(message)
        self.retry, self.wait = retry, wait


# Settings ----------------------------------------------------------------------------------------
# Kept apart from db.get_settings(), because most of this is secret.


def load() -> dict:
    row = db.one("SELECT value FROM settings WHERE key = 'alerts'")
    saved = json.loads(row["value"]) if row else {}
    return {"channels": saved.get("channels", {}), "events": {e: saved.get("events", {}).get(e, True) for e in EVENTS}}


def _change(change) -> None:
    with _settings_lock:
        saved = load()
        change(saved)
        db.set_setting("alerts", saved)


def save_events(events: dict[str, bool]) -> None:
    _change(lambda s: s["events"].update({e: on for e, on in events.items() if e in EVENTS}))


def save_channel(name: str, given: dict) -> None:
    """Send a test message, and keep the channel only when that worked."""
    old = load()["channels"].get(name) or {}
    channel = _clean(name, given, old)
    test(name, channel)
    _change(lambda s: s["channels"].update({name: channel}))


def remove_channel(name: str) -> None:
    _change(lambda s: s["channels"].pop(name, None))
    sender.results.pop(name, None)


def test(name: str, channel: dict | None = None) -> None:
    channel = channel or load()["channels"].get(name)
    if not channel:
        raise HTTPException(404, "This alert channel is not set up.")
    try:
        SEND[name](channel, Alert("test", "Alerts from ModelVault work", "This is a test message."))
    except AlertError as e:
        raise HTTPException(422, str(e))
    sender.results.pop(name, None)


def view() -> dict:
    """What Settings shows. Webhooks, tokens and keys never leave the server."""
    saved = load()
    channels = {}
    for name, c in saved["channels"].items():
        secret = c.get("token") or c.get("key") or (c["url"] if name == "discord" else "")
        channels[name] = {
            "url": None if name == "discord" else c["url"],
            "hint": f"…{secret[-4:]}" if secret else None,
            "insecure": c.get("insecure", False),
            "error": sender.results.get(name),
        }
    return {"channels": channels, "events": saved["events"]}


def web_address(url: str) -> SplitResult:
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and parts.hostname and not parts.username and parts.port != 0
    except ValueError:
        valid = False
    if not valid or parts.query or parts.fragment:
        raise HTTPException(422, "Enter a full address that starts with http:// or https://.")
    return parts


def _clean(name: str, given: dict, old: dict) -> dict:
    url = (given.get("url") or "").strip()
    secret = (given.get("secret") or "").strip()
    if name == "discord":
        if not DISCORD.fullmatch(url):
            raise HTTPException(422, "That is not a Discord webhook address. It starts with https://discord.com/api/webhooks/.")
        return {"url": url}

    url = url.rstrip("/")
    parts = web_address(url)
    # A saved secret is only ever sent to the address it was saved for.
    if not secret and old.get("url") == url:
        secret = old.get("token") or old.get("key") or ""
    if secret and not (secret.isascii() and secret.isprintable()):
        raise HTTPException(422, "The token or key contains characters that do not belong there. Copy it again.")
    if name == "ntfy":
        if not TOPIC.fullmatch(parts.path.removeprefix("/")):
            raise HTTPException(422, "Add the topic to the address, for example https://ntfy.sh/my-topic.")
        return {"url": url, "token": secret}
    url = url.removesuffix("/graphql")
    if urlsplit(url).path:
        raise HTTPException(422, "Enter only the address of your Unraid server, for example http://192.168.1.10.")
    if not secret and old.get("url") == url:
        secret = old.get("key") or ""
    if not secret:
        raise HTTPException(422, "Enter an API key from your Unraid server.")
    return {"url": url, "key": secret, "insecure": bool(given.get("insecure"))}


# Channels ----------------------------------------------------------------------------------------


def _post(service: str, url: str, body: dict, headers: dict | None = None, verify: bool = True) -> httpx2.Response:
    headers = {"user-agent": f"ModelVault/{config.VERSION}", **(headers or {})}
    try:
        r = httpx2.post(url, json=body, headers=headers, verify=verify, timeout=httpx2.Timeout(15, connect=10))
    except httpx2.HTTPError as e:
        if "CERTIFICATE_VERIFY_FAILED" in str(e):
            raise AlertError(f"{service} uses a certificate this server does not trust.")
        raise AlertError(f"Could not reach {service} ({type(e).__name__}). Check the address and the network.", retry=True)
    if r.status_code == 429:
        try:
            wait = min(3600.0, max(0.0, float(r.headers.get("retry-after", 0))))
        except ValueError:
            wait = 0
        raise AlertError(f"{service} is receiving too many messages from this server.", retry=True, wait=wait)
    if r.status_code >= 500:
        raise AlertError(f"{service} answered with an error ({r.status_code}).", retry=True)
    return r


def _json(r: httpx2.Response) -> dict:
    try:
        body = r.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _link(alert: Alert) -> str | None:
    return config.PUBLIC_URL + alert.page if config.PUBLIC_URL and alert.page else None


def _discord(channel: dict, alert: Alert) -> None:
    def plain(text: str, limit: int) -> str:
        # Model names are full of underscores, which Discord would turn into italics.
        return re.sub(r"([\\*_~`|\[\]])", r"\\\1", text[: limit // 2])

    color = {"finished": 0x2F9E6E, "failed": 0xD64545}.get(alert.event, 0x3B82C4)
    embed = {"title": plain(alert.title, 256), "description": plain(alert.text, 4096), "color": color}
    if link := _link(alert):
        embed["url"] = link
    r = _post("Discord", channel["url"], {
        "username": "ModelVault", "avatar_url": ICON, "embeds": [embed], "allowed_mentions": {"parse": []},
    })
    if r.status_code in (401, 403, 404):
        raise AlertError("Discord does not know this webhook. It may have been deleted.")
    if not r.is_success:
        raise AlertError(f"Discord refused the message ({r.status_code}). {str(_json(r).get('message', ''))[:200]}".strip())


def _ntfy(channel: dict, alert: Alert) -> None:
    server, topic = channel["url"].rsplit("/", 1)
    body = {
        "topic": topic,
        "title": alert.title[:250],
        "message": alert.text[:1000],
        "tags": [{"finished": "white_check_mark", "failed": "warning", "updates": "arrow_up"}.get(alert.event, "bell")],
        "priority": 4 if alert.event == "failed" else 3,
    }
    if link := _link(alert):
        body["click"] = link
    r = _post("ntfy", server, body, {"authorization": f"Bearer {channel['token']}"} if channel["token"] else None)
    if r.status_code in (401, 403):
        raise AlertError("ntfy refused access to this topic. Check the access token.")
    if r.is_redirect:
        raise AlertError("ntfy sent ModelVault to another address. Check whether it should start with https://.")
    if not r.is_success:
        raise AlertError(f"ntfy refused the message ({r.status_code}). {str(_json(r).get('error', ''))[:200]}".strip())
    if not _json(r).get("id"):
        raise AlertError("This address does not answer like an ntfy server.")


def _unraid(channel: dict, alert: Alert) -> None:
    r = _post(
        "Unraid", channel["url"] + "/graphql",
        {"query": CREATE, "variables": {"input": {
            "title": "ModelVault", "subject": alert.title[:250], "description": alert.text[:1000],
            "importance": "WARNING" if alert.event == "failed" else "INFO",
        }}},
        {"x-api-key": channel["key"]},
        verify=not channel["insecure"],
    )
    if r.is_redirect:
        to = urlsplit(r.headers.get("location", ""))
        hint = f"Use {to.scheme}://{to.netloc} instead." if to.netloc else "Check the address."
        raise AlertError(f"Unraid sent ModelVault to another address. {hint}")
    body = _json(r)
    if ((body.get("data") or {}).get("createNotification") or {}).get("id"):
        return
    problems = json.dumps(body.get("errors") or body).lower()
    if "offline" in problems:
        raise AlertError("The Unraid API is not running.", retry=True)
    if r.status_code == 401 or any(w in problems for w in ("unauthenticated", "unauthorized", "invalid api key", "validation failed")):
        raise AlertError("Unraid rejected this API key.")
    if r.status_code == 403 or "forbidden" in problems:
        raise AlertError("This API key may not create notifications. Give it the Notifications permission in Unraid.")
    if not body:
        raise AlertError("This address does not answer like the Unraid API, which needs Unraid 7.2 or newer.")
    raise AlertError("The Unraid API did not accept the message.")


SEND = {"discord": _discord, "ntfy": _ntfy, "unraid": _unraid}


# Sending -----------------------------------------------------------------------------------------


@dataclass
class Waiting:
    due: float
    alert: Alert
    channel: str | None = None  # None: not yet divided over the channels
    tries: int = 0


class Sender:
    def __init__(self):
        self.waiting: list[Waiting] = []
        self.changed = threading.Condition()
        self.closing = False
        self.thread: threading.Thread | None = None
        self.results: dict[str, dict] = {}  # {"at", "message"} for channels whose last alert was not delivered

    def start(self) -> None:
        self.closing, self.waiting = False, []
        self.thread = threading.Thread(target=self._work, name="alerts", daemon=True)
        self.thread.start()

    def shutdown(self) -> None:
        with self.changed:
            self.closing = True
            self.changed.notify_all()
        if self.thread:
            self.thread.join(5)

    def add(self, alert: Alert) -> None:
        self._put(Waiting(time.monotonic(), alert))

    def _put(self, *items: Waiting) -> None:
        with self.changed:
            self.waiting = [*self.waiting, *items][-MAX_WAITING:]
            self.changed.notify_all()

    def _next(self) -> Waiting | None:
        """Blocks until something is due. None when the server shuts down and nothing is due any more."""
        with self.changed:
            while True:
                now = time.monotonic()
                first = min(self.waiting, key=lambda w: w.due, default=None)
                if first and first.due <= now:
                    self.waiting.remove(first)
                    return first
                if self.closing:
                    return None
                self.changed.wait(first.due - now if first else None)

    def _work(self) -> None:
        while item := self._next():
            try:
                self._handle(item)
            except Exception:
                log.exception("alert")

    def _handle(self, item: Waiting) -> None:
        settings = load()
        if item.channel is None:
            if settings["events"][item.alert.event]:
                self._put(*(Waiting(item.due, item.alert, name) for name in settings["channels"]))
            return
        channel = settings["channels"].get(item.channel)
        if not channel:
            return  # removed in the meantime
        try:
            SEND[item.channel](channel, item.alert)
            self.results.pop(item.channel, None)
        except AlertError as e:
            log.warning("alert via %s: %s", item.channel, e)
            self.results[item.channel] = {"at": time.time(), "message": str(e)}
            if e.retry and item.tries < len(RETRY_AFTER):
                wait = max(e.wait, RETRY_AFTER[item.tries])
                self._put(Waiting(time.monotonic() + wait, item.alert, item.channel, item.tries + 1))


sender = Sender()


# Events ------------------------------------------------------------------------------------------


def _size(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def download_finished(job: dict) -> None:
    sender.add(Alert(
        "finished", f"{job['repo'].split('/')[-1]} {job['label']} is ready",
        f"{_size(job['total_bytes'])} saved in {job['repo']}.", "/library",
    ))


def download_failed(job: dict, reason: str) -> None:
    sender.add(Alert("failed", f"{job['repo'].split('/')[-1]} {job['label']} did not download", reason, "/downloads"))


def updates_found(names: list[str]) -> None:
    shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
    title = "A model has a newer version" if len(names) == 1 else f"{len(names)} models have a newer version"
    sender.add(Alert("updates", title, f"{shown}. Update from the Library in ModelVault.", "/library"))
