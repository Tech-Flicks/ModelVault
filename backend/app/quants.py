"""Turn a repository's flat file list into downloadable variants. `safetensors.py` does the same for that format.

A variant is everything one quant needs: a single .gguf, or every shard of a split one.
Files that only make sense next to a model (vision projectors, draft heads, tables that several
quants share) are companions.
"""

import re
from pathlib import PurePosixPath

SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
QUANT = re.compile(
    r"(?<![A-Za-z0-9])"
    r"((?:UD-)?(?:"
    r"IQ\d(?:_[A-Z0-9]+)*"
    r"|TQ\d_\d"
    r"|Q\d+(?:_[A-Z0-9]+)*"
    r"|MXFP\d+(?:_[A-Z0-9]+)*"
    r"|BF16|FP?16|FP?32"
    r"))(?![A-Za-z0-9])",
    re.I,
)
# `ngram/M-ngram-BF16.gguf`: a lookup table that llama.cpp reads from disk, not a model.
TABLE = re.compile(r"(^|/)n-?gram/[^/]+$|[-_.]n-?gram([-_.](" + QUANT.pattern + r"))?\.gguf$", re.I)
BITS = re.compile(r"(?:IQ|TQ|Q|MXFP|BF|FP|F)(\d+)")


def quant_label(path: str) -> str | None:
    """The quant named by a file, or by the folder it sits in when the file does not say."""
    name = SHARD.sub("", path)
    parts = PurePosixPath(name).parts
    for part in reversed(parts):
        found = QUANT.findall(re.sub(r"\.gguf$", "", part, flags=re.I))
        if found:
            return found[-1].upper()
    return None


def bits(label: str | None) -> int | None:
    m = BITS.search(label or "")
    return int(m.group(1)) if m else None


def companion_kind(path: str) -> str | None:
    p = PurePosixPath(path.lower())
    if "mmproj" in p.name:
        return "vision"
    if p.name.startswith("mtp-") or "mtp" in p.parts[:-1]:
        return "draft"
    if TABLE.search(path):
        return "table"
    return None


def is_model_file(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    # An importance matrix can be stored as GGUF but it is a build input, not a model.
    # Quants made with one often carry the word too, so a name with a quant in it stays.
    return name.endswith(".gguf") and not ("imatrix" in name and not quant_label(name))


def shard_info(path: str) -> tuple[str, int, int]:
    """(group key, shard number, shard count). Unsplit files are shard 1 of 1."""
    m = SHARD.search(path)
    if not m:
        return path, 1, 1
    return path[: m.start()] + ".gguf", int(m.group(1)), int(m.group(2))


def group(files: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split [{path, size, sha256}] into (variants, companions), smallest first."""
    groups: dict[str, dict] = {}
    for f in files:
        if not is_model_file(f["path"]):
            continue
        key, _, count = shard_info(f["path"])
        g = groups.setdefault(key, {"key": key, "files": [], "shards": count})
        g["files"].append(f)

    variants, companions = [], []
    for g in groups.values():
        g["files"].sort(key=lambda f: f["path"])
        g["size"] = sum(f["size"] or 0 for f in g["files"])
        g["quant"] = quant_label(g["key"])
        g["bits"] = bits(g["quant"])
        g["name"] = PurePosixPath(g["key"]).stem
        g["format"], g["label"] = "gguf", g["quant"] or g["name"]
        g["complete"] = len(g["files"]) == g["shards"]
        kind = companion_kind(g["key"])
        if kind:
            companions.append({**g, "kind": kind})
        else:
            variants.append(g)
    variants.sort(key=lambda g: (g["size"], g["key"]))
    companions.sort(key=lambda g: (g["kind"], _projector_rank(g)))

    # A repository holding only a projector still has to be downloadable.
    if not variants:
        variants, companions = companions, []
    return variants, companions


def _projector_rank(g: dict) -> tuple:
    # F16 is the projector format every llama.cpp build can load.
    order = {"F16": 0, "FP16": 0, "BF16": 1, "Q8_0": 2, "F32": 3, "FP32": 3}
    return order.get(g["quant"], 4), g["key"]


def pair_tables(variants: list[dict], companions: list[dict]) -> str | None:
    """Complete split quants whose one missing part is a table stored once for all of them.

    The publisher expects the table next to the model under the missing part's name. Such a variant
    gets that name as `table_part`. Returns the table to use by default, if any quant needs one.
    """
    tables = [c for c in companions if c["kind"] == "table" and c["shards"] == 1]
    if not tables:
        return None
    paired = False
    for v in variants:
        missing = set(range(1, v["shards"] + 1)) - {shard_info(f["path"])[1] for f in v["files"]}
        if len(missing) == 1 and 1 not in missing:
            stem = v["key"].removesuffix(".gguf")
            v["table_part"] = f"{stem}-{missing.pop():05d}-of-{v['shards']:05d}.gguf"
            v["complete"] = paired = True
    # The largest is the original precision. The others are space savers.
    return max(tables, key=lambda t: t["size"])["key"] if paired else None


def default_companions(companions: list[dict]) -> list[str]:
    """One vision projector. Without it a vision model loads as text only."""
    for c in companions:
        if c["kind"] == "vision" and c["complete"]:
            return [c["key"]]
    return []
