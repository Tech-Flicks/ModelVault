"""Read the header of a GGUF file: enough to describe a model, never the tensors."""

import struct
from pathlib import Path

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
MAX_ITEMS = 5_000_000  # a corrupt count must not turn into an endless loop
MAX_KEPT = 1024


class GGUFError(ValueError):
    pass


class _Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) != n:
            raise GGUFError("file ends inside its header")
        return data

    def num(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.num("<Q")
        if n > 64 * 1024 * 1024:
            raise GGUFError("unreasonable string length")
        return self.take(n).decode("utf-8", "replace")

    def value(self, kind: int):
        if kind in SCALARS:
            return self.num(SCALARS[kind])
        if kind == STRING:
            return self.string()
        if kind != ARRAY:
            raise GGUFError(f"unknown value type {kind}")
        inner, count = self.num("<I"), self.num("<Q")
        if count > MAX_ITEMS:
            raise GGUFError("unreasonable array length")
        if inner in SCALARS and count <= MAX_KEPT:
            return [self.num(SCALARS[inner]) for _ in range(count)]  # one number per layer
        if inner in SCALARS:
            self.f.seek(struct.calcsize(SCALARS[inner]) * count, 1)
        else:
            for _ in range(count):
                self.value(inner)
        return None  # tokenizer tables: skipped, nobody needs them here


def _start(r: _Reader) -> tuple[int, int]:
    """How many tensors and key-value pairs the file has."""
    if r.take(4) != b"GGUF":
        raise GGUFError("not a GGUF file")
    if r.num("<I") < 2:
        raise GGUFError("GGUF version 1 is not supported")
    tensors, pairs = r.num("<Q"), r.num("<Q")
    if tensors > MAX_ITEMS or pairs > MAX_ITEMS:
        raise GGUFError("unreasonable header counts")
    return tensors, pairs


def shape(f) -> dict:
    """The pairs that describe the model. They come before the large tokenizer tables, so `f` is read no further."""
    r = _Reader(f)
    meta = {}
    for _ in range(_start(r)[1]):
        key = r.string()
        if key.startswith("tokenizer.") and f"{meta.get('general.architecture')}.block_count" in meta:
            break
        meta[key] = r.value(r.num("<I"))
    return meta


def read(path: Path) -> dict:
    with open(path, "rb", buffering=1024 * 1024) as f:
        r = _Reader(f)
        tensors, pairs = _start(r)
        meta = {}
        for _ in range(pairs):
            key = r.string()
            meta[key] = r.value(r.num("<I"))
        params = 0
        for _ in range(tensors):
            r.string()
            size = 1
            for _ in range(r.num("<I")):
                size *= r.num("<Q")
            params += size
            r.take(12)  # type and offset
    arch = meta.get("general.architecture")
    return {
        "architecture": arch,
        "name": meta.get("general.name"),
        "context_length": meta.get(f"{arch}.context_length"),
        "params": params,
        "has_chat_template": bool(meta.get("tokenizer.chat_template")),
        "has_tokenizer": "tokenizer.ggml.tokens" in meta,
        "pooling": meta.get(f"{arch}.pooling_type"),  # set for embedding and reranking models
    }
