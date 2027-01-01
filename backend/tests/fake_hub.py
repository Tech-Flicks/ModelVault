"""A small local stand-in for huggingface.co, for tests that must not depend on the internet.

It serves the same routes and response shapes ModelVault uses. It does not speak Xet, so these
tests cover the HTTP engine. `live_check.py` covers the real service, Xet included.
"""

import hashlib
import json
import re
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

SHA = "a" * 40
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc0f01f0005000"
    "1ff56c72f0d0000000049454e44ae426082"
)


def gguf(payload: int, arch="llama", name="Tiny", seed=0, shape=None) -> bytes:
    """A valid GGUF header describing one tensor, followed by filler."""

    def s(text):
        return struct.pack("<Q", len(text)) + text.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, 1, 4 + len(shape or {}))
    out += s("general.architecture") + struct.pack("<I", 8) + s(arch)
    out += s("general.name") + struct.pack("<I", 8) + s(name)
    out += s(f"{arch}.context_length") + struct.pack("<II", 4, 4096)
    for key, value in (shape or {}).items():
        numbers = value if isinstance(value, list) else [value]
        out += s(f"{arch}.{key}") + (struct.pack("<IIQ", 9, 4, len(numbers)) if numbers is value else struct.pack("<I", 4))
        out += struct.pack(f"<{len(numbers)}I", *numbers)
    out += s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("bc")
    out += s("token_embd.weight") + struct.pack("<IQQIQ", 2, 1000, 2000, 0, 0)
    block = hashlib.sha256(str(seed).encode()).digest() * 2048
    return out + (block * (payload // len(block) + 1))[:payload]


def safetensors(values: int, dtype="BF16", seed=0, tensor="model.layers.0.weight") -> bytes:
    """One tensor of 16-bit values."""
    header = json.dumps({"__metadata__": {"format": "pt"}, tensor: {"dtype": dtype, "shape": [values], "data_offsets": [0, values * 2]}}).encode()
    block = hashlib.sha256(str(seed).encode()).digest() * 2048
    return struct.pack("<Q", len(header)) + header + (block * (values * 2 // len(block) + 1))[: values * 2]


def is_text(name: str) -> bool:
    """Stored in Git itself, so there is no SHA-256 for it."""
    return name.endswith((".json", ".txt", ".jinja"))


class FakeHub:
    def __init__(self):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.extra: dict[str, dict] = {}
        self.fail_after: int | None = None  # drop connections after this many more bytes
        self.delay = threading.Event()
        self.delay.set()
        self.requests: list[tuple[str, str, dict]] = []
        self.corrupt = False
        self.aa_models: list[dict] = []  # also stands in for artificialanalysis.ai, two models a page
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def reply(self, code, body=b"", kind="application/json", **headers):
                self.send_response(code)
                self.send_header("content-type", kind)
                headers.setdefault("content_length", str(len(body)))
                for k, v in headers.items():
                    self.send_header(k.replace("_", "-"), v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def json(self, data, **headers):
                self.reply(200, json.dumps(data).encode(), **headers)

            def do_HEAD(self):
                self.do_GET()

            def do_GET(self):
                url = urlparse(self.path)
                path, query = unquote(url.path), parse_qs(url.query)
                hub.requests.append((self.command, path, {k.lower(): v for k, v in self.headers.items()}))
                if path == "/api/models":
                    q = query.get("search", [""])[0].lower()
                    filters = query.get("filter", [])
                    found = [
                        hub.describe(r) for r in hub.repos
                        if q in r.lower() and all(f in hub.describe(r)["tags"] for f in filters)
                    ]
                    if query.get("cursor") == ["two"]:
                        return self.json(found[1:])
                    if len(found) > 1 and "limit" in query and not q:
                        return self.json(found[:1], link=f'<{hub.url}/api/models?cursor=two>; rel="next"')
                    return self.json(found)
                if path == "/aa/language/models/free":
                    if self.headers.get("x-api-key") != "aa_good":
                        return self.reply(401)
                    page = int(query["page"][0])
                    return self.json({
                        "tier": "free", "intelligence_index_version": 5.1, "data": hub.aa_models[page * 2 - 2 : page * 2],
                        "pagination": {"page": page, "page_size": 2, "has_more": page * 2 < len(hub.aa_models)},
                    })
                if path == "/api/whoami-v2":
                    ok = self.headers.get("authorization") == "Bearer hf_good"
                    return self.json({"name": "tester"}) if ok else self.reply(401)
                if m := re.fullmatch(r"/api/organizations/([^/]+)/overview", path):
                    known = m[1] in ("Acme", "Base")
                    return self.json({"avatarUrl": f"/avatars/{m[1]}.png"}) if known else self.reply(404)
                if path.startswith("/avatars/"):
                    return self.reply(200, PNG, "image/png")
                if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)(?:/revision/([^/]+))?", path):
                    return self.json(hub.describe(m[1], files=True)) if m[1] in hub.repos else self.reply(401)
                if m := re.fullmatch(r"/([^/]+/[^/]+)/raw/main/README.md", path):
                    return self.reply(200, b"---\nlicense: mit\n---\n# Hello\n", "text/plain")
                if m := re.fullmatch(r"/([^/]+/[^/]+)/resolve/([^/]+)/(.+)", path):
                    data = hub.repos.get(m[1], {}).get(m[3])
                    if data is None:
                        return self.reply(404, x_error_code="EntryNotFound")
                    if hub.extra.get(m[1], {}).get("gated") and not self.headers.get("authorization"):
                        return self.reply(401, x_error_code="GatedRepo")
                    if is_text(m[3]):
                        return self.reply(200, data, "text/plain", x_repo_commit=SHA, etag=f'"{hashlib.sha1(data).hexdigest()}"')
                    return self.reply(
                        302, location=f"{hub.cdn}/cdn/{m[1]}/{m[3]}", x_repo_commit=SHA,
                        x_linked_size=str(len(data)), x_linked_etag=f'"{hashlib.sha256(data).hexdigest()}"',
                    )
                if m := re.fullmatch(r"/cdn/([^/]+/[^/]+)/(.+)", path):
                    return self.cdn(hub.repos[m[1]][m[2]])
                self.reply(404)

            def cdn(self, data):
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("range", ""))
                start, end = (int(m[1]), int(m[2]) + 1) if m else (0, len(data))
                body = data[start:end]
                if hub.corrupt:
                    body = b"\0" * len(body)
                self.send_response(206 if m else 200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                for i in range(0, len(body), 65536):
                    hub.delay.wait(10)
                    piece = body[i : i + 65536]
                    if hub.fail_after is not None:
                        hub.fail_after -= len(piece)
                        if hub.fail_after < 0:
                            self.close_connection = True
                            self.connection.close()
                            return
                    try:
                        self.wfile.write(piece)
                    except OSError:
                        self.close_connection = True
                        return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.cdn = f"http://localhost:{self.server.server_port}"  # another origin, like the real CDN
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def describe(self, repo: str, files=False) -> dict:
        extra = self.extra.get(repo, {})
        kind = "safetensors" if any(n.endswith(".safetensors") for n in self.repos.get(repo, ())) else "gguf"
        out = {
            "id": repo, "downloads": 1234, "likes": 56, "lastModified": "2026-12-01T10:00:00.000Z",
            "tags": [kind, "license:mit", *extra.get("tags", [])], "pipeline_tag": "text-generation",
            "gated": extra.get("gated", False),         }
        if kind == "gguf":
            out["gguf"] = {"total": 7_000_000_000, "architecture": "llama"}
        else:
            out["safetensors"] = {"total": 8_000_000_000, "parameters": {"BF16": 8_000_000_000}}
            out["config"] = {"model_type": "qwen3"}
        if files:
            out["sha"] = SHA
            out["siblings"] = [
                {"rfilename": n, "size": len(d), "blobId": hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()} if is_text(n) else
                {"rfilename": n, "size": len(d), "lfs": {"sha256": hashlib.sha256(d).hexdigest(), "size": len(d)}}
                for n, d in self.repos[repo].items()
            ] + [{"rfilename": "README.md", "size": 30}, {"rfilename": "../evil-Q4_0.gguf", "size": 3}]
        return out
