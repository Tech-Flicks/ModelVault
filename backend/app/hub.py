"""Everything ModelVault asks Hugging Face, except the downloads themselves."""

import hashlib
import json
import re
import threading
import time
from urllib.parse import parse_qs, quote, unquote, urljoin, urlparse

import httpx2
from fastapi import HTTPException

from . import config, db, gguf, memory, quants, safetensors

REPO = re.compile(r"^[A-Za-z0-9][\w.\-]{0,95}/[A-Za-z0-9_][\w.\-]{0,95}$")
OWNER = re.compile(r"^[A-Za-z0-9][\w.\-]{0,95}$")
SORTS = {"trending": "trendingScore", "downloads": "downloads", "likes": "likes", "updated": "lastModified", "new": "createdAt"}
FORMATS = ("gguf", "safetensors")  # also the tags Hugging Face filters by
LIST_FIELDS = ["author", "createdAt", "downloads", "gated", "gguf", "lastModified", "likes", "pipeline_tag", "safetensors", "tags"]
PAGE = 24

_http = httpx2.Client(
    timeout=httpx2.Timeout(20, connect=10),
    follow_redirects=True,
    headers={"user-agent": f"ModelVault/{config.VERSION}"},
)
_cache: dict[str, tuple[float, object]] = {}
_cache_lock = threading.Lock()


def _cached(key: str, ttl: float, load):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
    value = load()
    with _cache_lock:
        if len(_cache) > 1000:
            _cache.clear()
        _cache[key] = (now + ttl, value)
    return value


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def auth_headers(token: str | None = None) -> dict:
    token = token or db.hf_token()
    return {"authorization": f"Bearer {token}"} if token else {}


def get(path: str, params=None, token: str | None = None) -> httpx2.Response:
    try:
        r = _http.get(config.HF_ENDPOINT + path, params=params, headers=auth_headers(token))
    except httpx2.HTTPError as e:
        raise HTTPException(502, f"Could not reach Hugging Face ({type(e).__name__}). Check the server's internet connection.")
    if r.is_success:
        return r
    if r.status_code in (401, 403, 404):
        # The Hub answers 401 for repositories that do not exist, so the two cannot be told apart.
        raise HTTPException(404, "Hugging Face has no public repository with that name, or your token cannot see it.")
    if r.status_code == 429:
        raise HTTPException(429, "Hugging Face is rate limiting this server. Add an access token in Settings to raise the limit.")
    raise HTTPException(502, f"Hugging Face answered with an error ({r.status_code}). Try again in a moment.")


def check_repo(repo: str) -> str:
    if not REPO.match(repo) or ".." in repo:
        raise HTTPException(422, f"“{repo}” is not a valid repository name. It should look like owner/model.")
    return repo


def base_model(tags: list[str]) -> str | None:
    """The model this repository was quantized from, taken from its tags."""
    found = None
    for tag in tags:
        if tag.startswith("base_model:"):
            name = tag.rsplit(":", 1)[-1]
            if tag.startswith("base_model:quantized:") and REPO.match(name):
                return name
            if not found and REPO.match(name):
                found = name
    return found


def quantized_from(tags: list[str]) -> str | None:
    """Like base_model, but only when the weights are the original's and not a fine-tune of them."""
    names = (t.removeprefix("base_model:quantized:") for t in tags if t.startswith("base_model:quantized:"))
    return next((n for n in names if REPO.match(n)), None)


def _tag(tags: list[str], prefix: str) -> str | None:
    return next((t[len(prefix):] for t in tags if t.startswith(prefix)), None)


def _summary(m: dict) -> dict:
    repo = m.get("id") or m.get("modelId") or ""
    tags = m.get("tags") or []
    gguf = m.get("gguf") or {}
    tensors = m.get("safetensors") or {}
    base = base_model(tags)
    return {
        "id": repo,
        "owner": repo.split("/")[0],
        "name": repo.split("/")[-1],
        "base_model": base,
        "quantized_from": quantized_from(tags),
        # A quantizer's avatar says little about the model, so show whoever made the original.
        "logo_org": (base or repo).split("/")[0],
        "downloads": m.get("downloads"),
        "likes": m.get("likes"),
        "updated_at": m.get("lastModified"),
        "created_at": m.get("createdAt"),
        "task": m.get("pipeline_tag"),
        "license": _tag(tags, "license:"),
        "gated": bool(m.get("gated")),
        "is_gguf": "gguf" in tags or bool(gguf),
        "params": gguf.get("total") or tensors.get("total"),
        "architecture": gguf.get("architecture") or (m.get("config") or {}).get("model_type"),
        "context_length": gguf.get("context_length"),
    }


def search(
    q: str = "", sort: str = "trending", author: str = "", task: str = "", size: str = "", cursor: str = "", format: str = "gguf"
) -> dict:
    params: list[tuple[str, str]] = [("filter", format), ("sort", SORTS.get(sort, "trendingScore")), ("limit", str(PAGE))]
    if q:
        params.append(("search", q))
    if author:
        params.append(("author", author))
    if task:
        params.append(("pipeline_tag", task))
    if size:
        params.append(("num_parameters", size))
    if cursor:
        params.append(("cursor", cursor))
    params += [("expand", f) for f in LIST_FIELDS]

    def load():
        r = get("/api/models", params)
        nxt = r.links.get("next", {}).get("url")
        return {
            "models": [_summary(m) for m in r.json()],
            "cursor": parse_qs(urlparse(nxt).query).get("cursor", [None])[0] if nxt else None,
        }

    return _cached(f"search:{params}", 60, load)


def find(q: str, author: str, task: str, size: str, limit: int, ttl: float = 300) -> list[dict]:
    """The most downloaded GGUF repositories for a search, without paging."""
    params = [("filter", "gguf"), ("sort", "downloads"), ("limit", str(limit))]
    params += [(k, v) for k, v in (("search", q), ("author", author), ("pipeline_tag", task), ("num_parameters", size)) if v]
    params += [("expand", f) for f in LIST_FIELDS]

    def load():
        return [_summary(m) for m in get("/api/models", params).json()]

    return _cached(f"find:{params}", ttl, load) if ttl else load()


def quantizations_of(repo: str) -> list[dict]:
    """GGUF repositories made from a base model, most downloaded first."""
    check_repo(repo)

    def load():
        params = [("filter", f"base_model:quantized:{repo}"), ("sort", "downloads"), ("limit", "60")]
        params += [("expand", f) for f in LIST_FIELDS]
        return [s for s in map(_summary, get("/api/models", params).json()) if s["is_gguf"]][:12]

    return _cached(f"quantized:{repo}", 300, load)


def read_model(repo: str, revision: str = "main") -> dict:
    check_repo(repo)
    path = f"/api/models/{repo}"
    if revision != "main":
        path += f"/revision/{quote(revision, safe='')}"
    data = get(path, {"blobs": "true"}).json()
    out = _summary(data)
    files = [
        {
            "path": s["rfilename"],
            "size": s.get("size") or (s.get("lfs") or {}).get("size") or 0,
            "sha256": (s.get("lfs") or {}).get("sha256"),
            "blob": None if s.get("lfs") else s.get("blobId"),  # small text files only have a Git hash
        }
        for s in data.get("siblings") or []
        if safe_path(s["rfilename"])
    ]
    variants, companions = quants.group(files)
    table = quants.pair_tables(variants, companions)
    variants += _safetensors(repo, data.get("sha") or revision, files, data)
    out.update(
        sha=data.get("sha"),
        tags=[t for t in data.get("tags") or [] if ":" not in t][:20],
        variants=variants,
        companions=companions,
        default_companions=quants.default_companions(companions) + ([table] if table else []),
        url=f"{config.HF_ENDPOINT}/{repo}",
    )
    return out


def _safetensors(repo: str, revision: str, files: list[dict], data: dict) -> list[dict]:
    def read_index(path: str) -> set[str] | None:
        try:
            listed = get(f"/{repo}/resolve/{quote(revision, safe='')}/{quote(path)}").json()["weight_map"]
            return set(listed.values())
        except (HTTPException, ValueError, KeyError, TypeError, AttributeError):
            return None

    usable = [f for f in files if f["path"].split("/")[0].lower() not in safetensors.COPIES]
    found = safetensors.group(usable, read_index, repo.split("/")[1])
    dtype = safetensors.summary((data.get("safetensors") or {}).get("parameters") or {}).get("dtype")
    for v in found:
        if dtype and v["kind"] == "model" and not v["root"] and not v["quant"]:
            v["quant"] = v["label"] = dtype
    return found


def model(repo: str, revision: str = "main") -> dict:
    return _cached(f"model:{repo}@{revision}", 120, lambda: read_model(repo, revision))


HEADER_MAX = 32 * 1024 * 1024
HEADER_TIME = 10.0


class _Body:
    """The start of a download as a file to read from, without waiting for the rest."""

    def __init__(self, r: httpx2.Response):
        self.chunks, self.rest = r.iter_bytes(65536), b""
        self.left, self.end = HEADER_MAX, time.monotonic() + HEADER_TIME

    def read(self, n: int) -> bytes:
        self.left -= n
        if self.left < 0:
            raise gguf.GGUFError("unreasonably long header")
        parts = [self.rest]
        have = len(self.rest)
        while have < n and (chunk := next(self.chunks, b"")):
            if time.monotonic() > self.end:
                raise gguf.GGUFError("the header took too long")
            parts.append(chunk)
            have += len(chunk)
        data = b"".join(parts)
        self.rest = data[n:]
        return data[:n]

    def seek(self, n: int, _whence: int) -> None:
        while n > 0:
            n -= len(self.read(min(n, 1024 * 1024))) or n


def context_memory(m: dict) -> dict | None:
    """What a model's context takes, read from the first bytes of a file. None when that is not possible."""
    variants = [v for v in m["variants"] if v["complete"] and v["format"] == "gguf"]
    if not variants:
        return None
    # The largest, because a small file can be a helper model. The first part of a split one has the header.
    path = max(variants, key=lambda v: v["size"])["files"][0]["path"]
    url = f"{config.HF_ENDPOINT}/{m['id']}/resolve/{quote(m['sha'] or 'main', safe='')}/{quote(path)}"
    key = f"memory:{url}"
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
    if hit and hit[0] > now:
        return hit[1]
    found, keep = None, 300
    try:
        headers = {**auth_headers(), "range": f"bytes=0-{HEADER_MAX - 1}", "accept-encoding": "identity"}
        with _http.stream("GET", url, headers=headers, timeout=5) as r:
            if r.is_success:
                found, keep = memory.context_memory(gguf.shape(_Body(r))), 86400
    except (httpx2.HTTPError, gguf.GGUFError):
        pass  # a guess is good enough to show the page
    with _cache_lock:
        _cache[key] = (now + keep, found)
    return found


def safe_path(path: str) -> bool:
    """File names come from the internet and become paths on the NAS."""
    parts = path.split("/")
    return bool(path) and "\\" not in path and "\0" not in path and not any(p in ("", ".", "..") for p in parts)


def readme(repo: str) -> str:
    check_repo(repo)

    def load():
        try:
            text = get(f"/{repo}/raw/main/README.md").text
        except HTTPException as e:
            if e.status_code == 404:
                return ""
            raise
        return re.sub(r"\A\ufeff?---\s*\n.*?\n---\s*(\n|\Z)", "", text, count=1, flags=re.S)

    return _cached(f"readme:{repo}", 600, load)


def parse_reference(text: str) -> dict | None:
    """Understand whatever people paste: a page, a file link, or an `ollama run hf.co/…` line.

    Returns {repo, revision, path, quant}, or None when the text is an ordinary search.
    """
    text = text.strip().strip("\"'")
    text = re.sub(r"^(ollama\s+(run|pull)|llama-(cli|server)\s+-hf)\s+", "", text)
    hosted = re.match(r"^(https?://)?(www\.)?(huggingface\.co|hf\.co)/", text, re.I)
    if text.startswith("hf://"):
        text, hosted = text[5:], True
    elif hosted:
        text = text[hosted.end():]
    elif "://" in text or " " in text:
        return None
    text = unquote(re.split(r"[?#]", text, maxsplit=1)[0]).strip("/")
    text = re.sub(r"^models/(?=[^/]+/[^/]+)", "", text)
    parts = text.split("/")
    if len(parts) < 2 or parts[0] in ("datasets", "spaces", "docs", "collections", "papers"):
        return None
    if not hosted and len(parts) != 2:
        return None
    name, _, quant = parts[1].partition(":")
    repo = f"{parts[0]}/{name}"
    if not REPO.match(repo):
        return None
    out = {"repo": repo, "revision": "main", "path": None, "quant": quant.upper() or None}
    if len(parts) > 3 and parts[2] in ("blob", "resolve", "tree", "raw"):
        out["revision"] = parts[3]
        out["path"] = "/".join(parts[4:]) or None
    elif len(parts) > 2 and parts[2] not in ("tree", "blob", "discussions", "commits"):
        out["path"] = "/".join(parts[2:])  # hf://owner/repo/file.gguf
    return out


def whoami(token: str) -> str:
    try:
        return get("/api/whoami-v2", token=token).json().get("name", "")
    except HTTPException as e:
        if e.status_code == 404:
            raise HTTPException(422, "Hugging Face rejected this token. Create a new one with read access and paste it again.")
        raise


# Logos -------------------------------------------------------------------------------------------

LOGO_HOSTS = ("huggingface.co", "hf.co", "gravatar.com")
LOGO_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif", "image/svg+xml", "image/avif"}
LOGO_MAX = 4 * 1024 * 1024


def _logo_host_ok(url: str) -> bool:
    if url.startswith(config.HF_ENDPOINT + "/"):
        return True
    u = urlparse(url)
    return u.scheme == "https" and any(u.hostname == h or (u.hostname or "").endswith("." + h) for h in LOGO_HOSTS)


def _avatar_url(owner: str) -> str | None:
    for kind in ("organizations", "users"):
        try:
            url = get(f"/api/{kind}/{owner}/overview").json().get("avatarUrl")
        except HTTPException as e:
            if e.status_code == 404:
                continue
            raise
        if url:
            return urljoin(config.HF_ENDPOINT + "/", url)
    return None


def logo(owner: str) -> tuple[bytes, str] | None:
    """The avatar of an organization or user, kept on disk for a week."""
    if not OWNER.match(owner):
        return None
    folder = config.DATA_DIR / "logos"
    folder.mkdir(parents=True, exist_ok=True)
    stem = hashlib.sha256(owner.lower().encode()).hexdigest()[:32]
    body, info = folder / stem, folder / f"{stem}.json"
    try:
        meta = json.loads(info.read_text())
        if time.time() - meta["at"] < (7 * 86400 if meta["type"] else 6 * 3600):
            return (body.read_bytes(), meta["type"]) if meta["type"] else None
    except (OSError, ValueError, KeyError):
        pass

    try:
        url = _avatar_url(owner)
        found = None
        if url and _logo_host_ok(url):
            r = _http.get(url)
            kind = r.headers.get("content-type", "").split(";")[0].strip()
            if r.is_success and kind in LOGO_TYPES and len(r.content) <= LOGO_MAX:
                found = (r.content, kind)
    except (HTTPException, httpx2.HTTPError):
        return None  # Hugging Face is unreachable: try again next time, do not remember a miss
    if found:
        body.write_bytes(found[0])
    info.write_text(json.dumps({"at": time.time(), "type": found[1] if found else None}))
    return found
