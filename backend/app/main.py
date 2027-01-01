"""HTTP routes."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders

from . import alerts, auth, config, db, hub, leaderboard, library, scores, serving, shares, watch
from .auth import admin_user, current_user
from .downloader import manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx2").setLevel(logging.WARNING)

CSP = (
    "default-src 'self'; img-src 'self' https: data:; style-src 'self' 'unsafe-inline'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init()
    auth.bootstrap_admin()
    try:
        config.PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logging.error("The models folder %s is not writable: %s. Check PUID and PGID.", config.MODELS_DIR, e)
    alerts.sender.start()
    manager.start()
    watch.start()
    serving.start()
    scores.refresh_if_old()
    yield
    watch.shutdown()
    serving.shutdown()
    manager.shutdown()
    alerts.sender.shutdown()


class Guard:
    """Security headers, plus a custom header on every change so other sites cannot forge requests."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("Content-Security-Policy", CSP)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "same-origin"
            await send(message)

        path, method = scope["path"], scope["method"]
        if path.startswith("/api/") and method not in ("GET", "HEAD", "OPTIONS"):
            if not any(k == b"x-modelvault" for k, _ in scope["headers"]):
                refused = JSONResponse({"detail": "Missing X-ModelVault header."}, 403)
                return await refused(scope, receive, send_with_headers)
        await self.app(scope, receive, send_with_headers)


app = FastAPI(title="ModelVault", version=config.VERSION, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(Guard)


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, e: RequestValidationError):
    first = e.errors()[0]
    field = first["loc"][-1] if first["loc"] else "request"
    return JSONResponse({"detail": f"{field}: {first['msg']}"}, 422)


# Accounts ----------------------------------------------------------------------------------------


class Credentials(BaseModel):
    username: str
    password: str = Field(max_length=1024)


@app.get("/api/health")
def health():
    db.one("SELECT 1")
    return {"ok": True, "version": config.VERSION}


@app.get("/api/auth/state")
def auth_state(request: Request):
    try:
        user = auth.public_user(current_user(request))
    except HTTPException:
        user = None
    return {"needs_setup": auth.needs_setup(), "user": user, "version": config.VERSION}


@app.post("/api/auth/setup")
def setup(body: Credentials, request: Request, response: Response):
    if not auth.needs_setup():
        raise HTTPException(409, "ModelVault is already set up. Sign in instead.")
    auth.start_session(auth.create_user(body.username, body.password, "admin"), request, response)
    return {"ok": True}


@app.post("/api/auth/login")
def login(body: Credentials, request: Request, response: Response):
    key = f"{auth.client_ip(request)}:{body.username.lower()}"
    auth.login_limit.check(key)
    user = db.one("SELECT * FROM users WHERE username = ?", (body.username.strip(),))
    if not auth.check_password(user and user["password_hash"], body.password):
        auth.login_limit.fail(key)
        raise HTTPException(401, "That username and password do not match.")
    auth.login_limit.clear(key)
    auth.start_session(user["id"], request, response)
    return {"ok": True}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    auth.end_session(request, response)
    return {"ok": True}


class PasswordChange(BaseModel):
    current: str = Field(max_length=1024)
    new: str = Field(min_length=8, max_length=1024)


@app.post("/api/auth/password")
def change_password(body: PasswordChange, request: Request, user: dict = Depends(current_user)):
    key = f"password:{user['id']}"
    auth.login_limit.check(key)
    if not auth.check_password(user["password_hash"], body.current):
        auth.login_limit.fail(key)
        raise HTTPException(403, "Your current password is not right.")
    db.run("UPDATE users SET password_hash = ? WHERE id = ?", (auth.hash_password(body.new), user["id"]))
    auth.end_other_sessions(user["id"], request)
    return {"ok": True}


class Prefs(BaseModel):
    vram_gb: float = Field(0, ge=0, le=4096)
    ram_gb: float = Field(0, ge=0, le=16384)


@app.put("/api/auth/prefs")
def save_prefs(body: Prefs, user: dict = Depends(current_user)):
    db.run("UPDATE users SET prefs = json_patch(prefs, ?) WHERE id = ?", (body.model_dump_json(), user["id"]))
    return {"ok": True}


ModelIds = Annotated[list[Annotated[str, Field(max_length=300)]], Field(max_length=5000)]


class Chart(BaseModel):
    """What someone shows on the leaderboard: a starting point, and what they changed about it."""

    base: Literal["top", "open", "none"] = "top"
    fits: Literal["any", "gpu", "memory"] = "any"
    added: ModelIds = []
    removed: ModelIds = []


@app.put("/api/auth/chart")
def save_chart(body: Chart, user: dict = Depends(current_user)):
    db.run("UPDATE users SET prefs = json_set(prefs, '$.chart', json(?)) WHERE id = ?", (body.model_dump_json(), user["id"]))
    return {"ok": True}


class NewUser(Credentials):
    role: Literal["admin", "member"] = "member"


@app.get("/api/users")
def users(_: dict = Depends(admin_user)):
    return [auth.public_user(u) for u in db.all("SELECT * FROM users ORDER BY id")]


@app.post("/api/users")
def add_user(body: NewUser, _: dict = Depends(admin_user)):
    return {"id": auth.create_user(body.username, body.password, body.role)}


@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, me: dict = Depends(admin_user)):
    if user_id == me["id"]:
        raise HTTPException(409, "You cannot delete your own account.")
    db.run("DELETE FROM users WHERE id = ?", (user_id,))
    return {"ok": True}


# Hugging Face ------------------------------------------------------------------------------------


@app.get("/api/hub/search")
def search(
    q: str = Query("", max_length=200),
    sort: str = "trending",
    author: str = Query("", max_length=96),
    task: str = Query("", max_length=60),
    size: str = Query("", pattern=r"^((min:\d+[KMBT]?)?,?(max:\d+[KMBT]?)?)$"),
    cursor: str = Query("", max_length=2000),
    _: dict = Depends(current_user),
):
    if sort == "score":
        return scores.search(q.strip(), author, task, size, cursor)
    found = hub.search(q.strip(), sort, author, task, size, cursor)
    return {**found, "models": scores.annotate(found["models"])}


@app.get("/api/hub/resolve")
def resolve(text: str = Query(max_length=2000), _: dict = Depends(current_user)):
    return {"match": hub.parse_reference(text)}


@app.get("/api/hub/models/{owner}/{name}")
def model(owner: str, name: str, revision: str = Query("main", max_length=200), _: dict = Depends(current_user)):
    return scores.annotate([hub.model(f"{owner}/{name}", revision)])[0]


@app.get("/api/hub/models/{owner}/{name}/readme")
def readme(owner: str, name: str, _: dict = Depends(current_user)):
    return {"markdown": hub.readme(f"{owner}/{name}")}


@app.get("/api/hub/models/{owner}/{name}/quantizations")
def quantizations(owner: str, name: str, _: dict = Depends(current_user)):
    return scores.annotate(hub.quantizations_of(f"{owner}/{name}"))


@app.get("/api/scores")
def score_status(_: dict = Depends(current_user)):
    return scores.status()


@app.get("/api/leaderboard")
def get_leaderboard(_: dict = Depends(current_user)):
    return leaderboard.view()


def _logo_response(owner: str | None) -> Response:
    found = hub.logo(owner) if owner else None
    if not found:
        return Response(status_code=404, headers={"Cache-Control": "max-age=3600"})
    # An SVG can carry scripts. Sandboxed, it is only ever a picture.
    headers = {"Cache-Control": "max-age=86400", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox"}
    return Response(found[0], media_type=found[1], headers=headers)


@app.get("/api/hub/logo/{owner}")
def logo(owner: str, _: dict = Depends(current_user)):
    return _logo_response(owner)


# Downloads ---------------------------------------------------------------------------------------


class NewDownload(BaseModel):
    repo: str
    revision: str = "main"
    variants: list[str] = Field(min_length=1, max_length=50)
    companions: list[str] | None = None  # None: whatever the model needs by default
    # Unix time. The browser works it out, so the container's time zone does not matter. None: right away.
    start_at: float | None = Field(None, gt=0, allow_inf_nan=False)


class Schedule(BaseModel):
    start_at: float = Field(gt=0, allow_inf_nan=False)


@app.get("/api/downloads")
def downloads(_: dict = Depends(current_user)):
    return manager.list()


@app.post("/api/downloads")
def add_download(body: NewDownload, user: dict = Depends(current_user)):
    return {"ids": manager.add(body.repo, body.revision, body.variants, body.companions, user["username"], body.start_at)}


@app.post("/api/downloads/clear")
def clear_downloads(_: dict = Depends(current_user)):
    manager.clear_finished()
    return {"ok": True}


@app.post("/api/downloads/{job_id}/schedule")
def schedule_download(job_id: int, body: Schedule, _: dict = Depends(current_user)):
    manager.schedule(job_id, body.start_at)
    return {"ok": True}


@app.post("/api/downloads/{job_id}/{action}")
def act_on_download(job_id: int, action: Literal["pause", "resume", "cancel"], _: dict = Depends(current_user)):
    getattr(manager, action)(job_id)
    return {"ok": True}


@app.delete("/api/downloads/{job_id}")
def remove_download(job_id: int, _: dict = Depends(current_user)):
    manager.remove(job_id)
    return {"ok": True}


# Library -----------------------------------------------------------------------------------------


class Key(BaseModel):
    key: str = Field(max_length=2000)


class Keys(BaseModel):
    keys: list[Annotated[str, Field(max_length=2000)]] = Field(min_length=1, max_length=5000)


@app.get("/api/library")
def list_library(_: dict = Depends(current_user)):
    served = serving.served()
    return [{**i, "served": served.get(i["key"])} for i in library.items()]


@app.get("/api/storage")
def storage(_: dict = Depends(current_user)):
    return library.storage()


@app.post("/api/library/delete")
def delete_models(body: Keys, _: dict = Depends(admin_user)):
    return library.delete(body.keys)


@app.post("/api/library/delete/preview")
def preview_delete(body: Keys, _: dict = Depends(admin_user)):
    return library.preview_delete(body.keys)


@app.post("/api/library/check")
def check_model(body: Key, _: dict = Depends(current_user)):
    library.start_check(body.key)
    return {"ok": True}


@app.get("/api/library/file")
def library_file(path: str = Query(max_length=2000), _: dict = Depends(current_user)):
    full = library.file(path)
    return FileResponse(full, filename=full.name, media_type="application/octet-stream")


@app.get("/api/library/updates")
def library_updates(_: dict = Depends(current_user)):
    return watch.check()


@app.get("/api/library/updates/latest")
def latest_updates(_: dict = Depends(current_user)):
    return watch.latest()


# Shares ------------------------------------------------------------------------------------------


class NewShare(Key):
    password: str | None = Field(None, max_length=1024)
    days: float | None = Field(None, gt=0, le=3650)


@app.get("/api/shares")
def list_shares(user: dict = Depends(current_user)):
    return shares.list_for(user)


@app.post("/api/shares")
def add_share(body: NewShare, user: dict = Depends(current_user)):
    return shares.create(user, body.key, body.password or None, body.days)


@app.delete("/api/shares/{share_id}")
def delete_share(share_id: int, user: dict = Depends(current_user)):
    shares.delete(user, share_id)
    return {"ok": True}


class Password(BaseModel):
    password: str = Field(max_length=1024)


@app.get("/api/public/shares/{token}")
def public_share(token: str, request: Request):
    return shares.public_view(token, request)


@app.post("/api/public/shares/{token}/unlock")
def unlock_share(token: str, body: Password, request: Request, response: Response):
    shares.unlock(token, body.password, request, response)
    return {"ok": True}


@app.get("/api/public/shares/{token}/logo")
def share_logo(token: str):
    return _logo_response(shares.logo_org(token))


@app.api_route("/s/{token}/{path:path}", methods=["GET", "HEAD"])
def share_file(token: str, path: str, request: Request):
    full = shares.file(token, path, request)
    return FileResponse(full, filename=full.name, media_type="application/octet-stream", headers={"Cache-Control": "private"})


# Settings ----------------------------------------------------------------------------------------


class SettingsIn(BaseModel):
    hf_token: str | None = Field(None, max_length=500)  # None: leave as it is, "": forget it
    aa_api_key: str | None = Field(None, max_length=500)  # same
    engine: Literal["auto", "http"] | None = None
    max_active: int | None = Field(None, ge=1, le=8)
    connections: int | None = Field(None, ge=1, le=32)
    speed_limit_mbps: float | None = Field(None, ge=0, le=100_000)


@app.get("/api/settings")
def get_settings(_: dict = Depends(admin_user)):
    out = db.get_settings()
    saved = out.pop("hf_token")
    saved_key = out.pop("aa_api_key")
    # The token and the key never leave the server.
    out["hf_token_source"] = "settings" if saved else "environment" if config.HF_TOKEN else None
    out["hf_token_hint"] = f"…{(saved or config.HF_TOKEN)[-4:]}" if saved or config.HF_TOKEN else None
    out["aa_api_key_source"] = "settings" if saved_key else "environment" if config.AA_API_KEY else None
    out["aa_api_key_hint"] = f"…{(saved_key or config.AA_API_KEY)[-4:]}" if saved_key or config.AA_API_KEY else None
    return out


@app.put("/api/settings")
def put_settings(body: SettingsIn, _: dict = Depends(admin_user)):
    values = body.model_dump(exclude_none=True)
    account = None
    if token := values.get("hf_token", "").strip():
        account = hub.whoami(token)
        values["hf_token"] = token
    if key := values.get("aa_api_key", "").strip():
        scores.refresh(key)  # also proves that the key works
        values["aa_api_key"] = key
    for key, value in values.items():
        db.set_setting(key, value)
    if "hf_token" in values:
        hub.clear_cache()  # gated and private repositories may have become visible
    if values.get("aa_api_key") == "":
        scores.forget()
    manager.wake.set()
    return {"ok": True, "account": account}


# Alerts ------------------------------------------------------------------------------------------

ChannelName = Literal["discord", "ntfy", "unraid"]


class ChannelIn(BaseModel):
    url: str = Field(max_length=500)
    secret: str = Field("", max_length=500)  # empty: keep the saved one, as long as the address is the same
    insecure: bool = False


class AlertsIn(BaseModel):
    finished: bool | None = None
    failed: bool | None = None
    updates: bool | None = None
    check_every: Literal["day", "week", "never"] | None = None


@app.get("/api/alerts")
def get_alerts(_: dict = Depends(admin_user)):
    return {**alerts.view(), "check": watch.status()}


@app.put("/api/alerts")
def put_alerts(body: AlertsIn, _: dict = Depends(admin_user)):
    values = body.model_dump(exclude_none=True)
    if every := values.pop("check_every", None):
        watch.set_every(every)
    alerts.save_events(values)
    return {"ok": True}


@app.put("/api/alerts/{name}")
def put_channel(name: ChannelName, body: ChannelIn, _: dict = Depends(admin_user)):
    alerts.save_channel(name, body.model_dump())
    return {"ok": True}


@app.post("/api/alerts/{name}/test")
def test_channel(name: ChannelName, _: dict = Depends(admin_user)):
    alerts.test(name)
    return {"ok": True}


@app.delete("/api/alerts/{name}")
def delete_channel(name: ChannelName, _: dict = Depends(admin_user)):
    alerts.remove_channel(name)
    return {"ok": True}


# Model servers -----------------------------------------------------------------------------------

ServerName = Literal["llama-swap", "llama-cpp"]


class ServerIn(BaseModel):
    root: str = Field("/models", max_length=1000)  # the models folder as that program sees it
    context: int = Field(0, ge=0, le=100_000_000)  # 0: whatever llama.cpp picks
    command: str = Field("", max_length=2000)  # llama-swap only
    url: str = Field("", max_length=500)  # llama.cpp only


@app.get("/api/servers")
def get_servers(_: dict = Depends(admin_user)):
    return serving.view()


@app.put("/api/servers/{name}")
def put_server(name: ServerName, body: ServerIn, _: dict = Depends(admin_user)):
    serving.save(name, body.model_dump())
    return {"ok": True}


@app.post("/api/servers/sync")
def sync_servers(_: dict = Depends(admin_user)):
    serving.sync()
    return {"ok": True}


@app.delete("/api/servers/{name}")
def delete_server(name: ServerName, _: dict = Depends(admin_user)):
    serving.remove(name)
    return {"ok": True}


# The web app -------------------------------------------------------------------------------------


@app.get("/api/{rest:path}")
def unknown_api(rest: str):
    raise HTTPException(404, "No such endpoint.")


@app.get("/{path:path}")
def web(path: str):
    full = (config.STATIC_DIR / path).resolve()
    if path and full.is_relative_to(config.STATIC_DIR) and full.is_file():
        hashed = path.startswith("assets/")
        return FileResponse(full, headers={"Cache-Control": "public, max-age=31536000, immutable" if hashed else "no-cache"})
    index = config.STATIC_DIR / "index.html"
    if not index.is_file():
        return JSONResponse({"detail": "The web app has not been built."}, 404)
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
