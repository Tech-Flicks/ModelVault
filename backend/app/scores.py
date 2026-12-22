"""Scores from Artificial Analysis. Optional: nothing here runs until an API key is saved.

Their list has no Hugging Face names, so models are matched by maker and name. A match has to be
exact once spelling differences are removed. When in doubt a model gets no score, because a missing
score is better than one that belongs to another model.
"""

import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
from fastapi import HTTPException

from . import config, db, hub

log = logging.getLogger(__name__)

MAX_AGE = 86400
RETRY = 3600  # after a failed refresh; the free plan allows 100 requests a day
MAX_PAGES = 20
SCAN = 16  # ranked models looked up on Hugging Face at a time
SCAN_LIMIT = 64  # and at most this many for one page of results

_http = httpx2.Client(timeout=httpx2.Timeout(30, connect=10), headers={"user-agent": f"ModelVault/{config.VERSION}"})
_refresh_lock = threading.Lock()
_index_lock = threading.Lock()
_index: tuple[object, dict | None] = (None, None)
_failed: dict | None = None  # {"at", "message"} of the last refresh, when it failed


def api_key() -> str | None:
    return db.get_settings()["aa_api_key"] or config.AA_API_KEY or None


# Fetching ----------------------------------------------------------------------------------------


def _file():
    return config.DATA_DIR / "artificial-analysis.json"


def _fetch(key: str) -> dict:
    models, page, version = [], 1, None
    while True:
        try:
            r = _http.get(f"{config.AA_ENDPOINT}/language/models/free", params={"page": page}, headers={"x-api-key": key})
        except httpx2.HTTPError as e:
            raise HTTPException(502, f"Could not reach Artificial Analysis ({type(e).__name__}). Check the server's internet connection.")
        if r.status_code in (401, 403):
            raise HTTPException(422, "Artificial Analysis rejected this key. Copy it again from your account there.")
        if r.status_code == 429:
            raise HTTPException(429, "This key has used up its Artificial Analysis requests for today. Try again tomorrow.")
        if not r.is_success:
            raise HTTPException(502, f"Artificial Analysis answered with an error ({r.status_code}). Try again later.")
        try:
            body = r.json()
            for m in body["data"]:
                evals = m.get("evaluations") or {}
                score = evals.get("artificial_analysis_intelligence_index")
                if score is None:
                    continue
                models.append({
                    "name": m["name"],
                    "slug": m.get("slug"),
                    "creator": (m.get("model_creator") or {}).get("name") or "",
                    "score": float(score),
                    "coding": evals.get("artificial_analysis_coding_index"),
                    "agentic": evals.get("artificial_analysis_agentic_index"),
                })
            version = body.get("intelligence_index_version")
            more = (body.get("pagination") or {}).get("has_more")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise HTTPException(502, "Artificial Analysis sent an answer ModelVault does not understand. An update may be needed.")
        if not more or page >= MAX_PAGES:
            break
        page += 1
    if not models:
        raise HTTPException(502, "Artificial Analysis sent an empty list. Try again later.")
    return {"at": time.time(), "version": version, "models": models}


def refresh(key: str) -> None:
    """Fetch the whole list and replace the saved one. The old list stays when this fails."""
    global _failed
    with _refresh_lock:
        try:
            data = _fetch(key)
        except HTTPException as e:
            _failed = {"at": time.time(), "message": e.detail}
            raise
        part = _file().with_suffix(".part")
        part.write_text(json.dumps(data))
        os.replace(part, _file())
        _failed = None


def refresh_if_old() -> None:
    """Start a refresh in the background when one is due, so no page ever waits for it."""
    key = api_key()
    if not key or _refresh_lock.locked() or (_failed and time.time() - _failed["at"] < RETRY):
        return
    index = _load()
    if index and time.time() - index["at"] < MAX_AGE:
        return

    def work():
        try:
            refresh(key)
        except HTTPException as e:
            log.warning("Scores were not updated: %s", e.detail)
        except OSError as e:
            log.warning("Scores could not be saved: %s", e)

    threading.Thread(target=work, daemon=True, name="scores").start()


def forget() -> None:
    global _failed
    _failed = None
    _file().unlink(missing_ok=True)


def status() -> dict:
    refresh_if_old()
    on = bool(api_key())
    index = _load() if on else None
    return {
        "enabled": on,
        "models": len(index["ranked"]) if index else 0,
        "updated_at": index["at"] if index else None,
        "version": index["version"] if index else None,
        "error": _failed["message"] if on and _failed else None,
    }


# Matching ----------------------------------------------------------------------------------------

# Makers whose name on Artificial Analysis differs from their Hugging Face organization.
ORGS = {
    "ai21labs": ["ai21labs"],
    "alibaba": ["qwen", "alibaba-nlp"],
    "allenai": ["allenai"],
    "alleninstituteforai": ["allenai"],
    "ai2": ["allenai"],
    "baidu": ["baidu"],
    "bytedanceseed": ["bytedance-seed"],
    "cohere": ["coherelabs", "cohereforai"],
    "deepseek": ["deepseek-ai"],
    "ibm": ["ibm-granite"],
    "instituteoffoundationmodels": ["llm360"],
    "kimi": ["moonshotai"],
    "lgairesearch": ["lgai-exaone"],
    "meta": ["meta-llama", "facebook"],
    "minimax": ["minimaxai"],
    "mistral": ["mistralai"],
    "moonshotai": ["moonshotai"],
    "nousresearch": ["nousresearch"],
    "servicenow": ["servicenow-ai"],
    "stepfun": ["stepfun-ai"],
    "xiaomi": ["xiaomimimo"],
    "zai": ["zai-org", "thudm"],
}
# How a model was run, not which model it is: "Qwen3.5 27B (Non-reasoning)", "gpt-oss-120b (High)".
SETTINGS = {"non", "nonreasoning", "reasoning", "thinking", "minimal", "low", "medium", "high", "xhigh", "max", "effort"}
SAME = {"instruct", "it", "chat", "hf", "bf16", "fp8", "fp16"}  # the same model with or without these
REASONS = {"thinking", "reasoning"}
# What a repository may add to the original's name and still hold the original model. Anything else,
# such as "abliterated", "distill" or "REAP", may mean the weights were changed.
PACKAGING = re.compile(
    r"gguf|ggml|i1|imat|imatrix|ud|mtp|gsq|rco|dynamic|quantized|quants?|\d?-?bit|\d+bit|"
    r"bf16|f16|f32|fp\d+|i?q\d\w*|[kmslx01]|xs|xl|xxs|" + "|".join(SAME)
)


def _tokens(name: str) -> list[str]:
    return [t for t in (t.strip(".") for t in re.split(r"[^a-z0-9.]+", name.lower().replace("+", " plus "))) if t]


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _made_by(creator: str, org: str) -> bool:
    known = ORGS.get(_plain(creator))
    return org.lower() in known if known else bool(_plain(creator)) and _plain(creator) == _plain(org)


def _key(tokens: list[str], creator: str) -> tuple:
    """Word order and the maker's name vary: "Llama 3.3 Instruct 70B" is Llama-3.3-70B-Instruct."""
    kept = [t for t in tokens if t not in SAME]
    short = [t for t in kept if t not in _tokens(creator)]
    return tuple(sorted(short or kept))


def _read_name(name: str) -> tuple[str, str | None]:
    """Split "Qwen3.5 27B (Reasoning)" into the model and the setting it was tested with."""
    settings = []

    def take(m):
        words = _tokens(m[1])
        if words and set(words) <= SETTINGS:
            settings.append(m[1].strip())
            return " "
        return m[0]  # "(Dec '24)" tells two models apart, so it stays part of the name

    return re.sub(r"\(([^()]*)\)", take, name).strip(), ", ".join(settings) or None


def _load() -> dict | None:
    """The saved list, grouped by model and ranked by each model's best score."""
    global _index
    try:
        stat = _file().stat()
    except OSError:
        return None
    stamp = (str(_file()), stat.st_mtime_ns, stat.st_size)
    with _index_lock:
        if _index[0] == stamp:
            return _index[1]
        try:
            data = json.loads(_file().read_text())
            index = _build(data)
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("The saved scores cannot be read and will be fetched again.")
            index = None
        _index = (stamp, index)
        return index


def _build(data: dict) -> dict:
    groups: dict[tuple, dict] = {}
    for m in data["models"]:
        name, setting = _read_name(m["name"])
        key = (m["creator"], _key(_tokens(name), m["creator"]))
        group = groups.setdefault(key, {"name": name, "creator": m["creator"], "key": key[1], "runs": []})
        words = set(_tokens(setting or ""))
        plain = "non" in words or "nonreasoning" in words or (not words and "instruct" in _tokens(name))
        group["runs"].append({
            "setting": setting, "slug": m["slug"], "score": m["score"], "coding": m["coding"], "agentic": m["agentic"],
            "reasons": False if plain else True if words & REASONS else None,
        })
    ranked = sorted(groups.values(), key=lambda g: -max(r["score"] for r in g["runs"]))
    for g in ranked:
        g["runs"].sort(key=lambda r: -r["score"])
    best = [g["runs"][0]["score"] for g in ranked]
    for g in ranked:
        g["rank"] = best.index(g["runs"][0]["score"]) + 1  # equal scores share a rank
    return {
        "at": data["at"],
        "version": data["version"],
        "ranked": ranked,
        "by_key": {(g["creator"], g["key"]): g for g in ranked},
        "creators": {g["creator"] for g in ranked},
    }


def _only_packaged(repo: str, original: str, creator: str) -> bool:
    owner, _, name = repo.partition("/")
    known = {*_tokens(original), *_tokens(owner), *_tokens(creator)}
    return all(t in known or PACKAGING.fullmatch(t) for t in _tokens(name))


def _find(index: dict, model: dict) -> tuple[dict, list[dict]] | None:
    """The ranked model behind a repository, and the test runs that apply to it."""
    original = model.get("quantized_from") or model["id"]
    org, _, name = original.partition("/")
    words = [t for t in _tokens(name) if t not in ("gguf", "ggml")]
    for creator in index["creators"]:
        if not _made_by(creator, org) or not _only_packaged(model["id"], original, creator):
            continue
        group = index["by_key"].get((creator, _key(words, creator)))
        if group:
            runs = group["runs"]
            if "instruct" in words:  # published apart from its reasoning sibling, so that one's score is not its own
                runs = [r for r in runs if r["reasons"] is not True]
            return (group, runs) if runs else None
        if REASONS & set(words):
            group = index["by_key"].get((creator, _key([w for w in words if w not in REASONS], creator)))
            runs = [r for r in group["runs"] if r["reasons"]] if group else []
            if runs:
                return group, runs
    return None


def _public(index: dict, model: dict) -> dict | None:
    found = _find(index, model)
    if not found:
        return None
    group, runs = found
    top = runs[0]
    return {
        "score": top["score"],
        "coding": top["coding"],
        "agentic": top["agentic"],
        "setting": top["setting"],
        # The rank belongs to the best run. A repository that only matches a weaker one has none.
        "rank": group["rank"] if top is group["runs"][0] else None,
        "ranked": len(index["ranked"]),
        "name": group["name"],
        "slug": top["slug"],
        "others": [{"setting": r["setting"], "score": r["score"]} for r in runs[1:]],
    }


def annotate(models: list[dict]) -> list[dict]:
    """Copies of the models with their score. The originals are shared by the cache."""
    refresh_if_old()
    index = _load() if api_key() else None
    return [{**m, "aa": _public(index, m) if index else None} for m in models]


# Sorting -----------------------------------------------------------------------------------------


def _search_text(group: dict) -> str:
    drop = SAME | set(_tokens(group["creator"]))
    words = [w for w in re.split(r"[\s_]+", group["name"]) if w.lower() not in drop]
    return "-".join(words) or group["name"]


def top_repo(index: dict, group: dict, task: str = "", size: str = "", ttl: float = 0, best_run: bool = False) -> dict | None:
    """The most downloaded GGUF repository of a ranked model. With best_run, its top score has to apply to it."""
    for m in hub.find(_search_text(group), "", task, size, limit=30, ttl=ttl):
        hit = _find(index, m)
        if hit and hit[0] is group and (not best_run or hit[1][0] is group["runs"][0]):
            return m
    return None


def search(q: str, author: str, task: str, size: str, cursor: str) -> dict:
    """Models with a score, best first. Hugging Face cannot sort by a score it does not know."""
    refresh_if_old()
    index = _load() if api_key() else None
    if not index:
        return {"models": [], "cursor": None}

    if q or author:
        found = annotate(hub.find(q, author, task, size, limit=200))
        return {"models": sorted((m for m in found if m["aa"]), key=lambda m: -m["aa"]["score"]), "cursor": None}

    # No search words: walk down the ranking and show the most downloaded repository of each model.
    ranked = index["ranked"]
    at = int(cursor) if cursor.isdecimal() else 0
    stop, out = min(len(ranked), at + SCAN_LIMIT), []
    with ThreadPoolExecutor(8) as pool:
        while at < stop and len(out) < hub.PAGE:
            batch = ranked[at : at + SCAN]
            out += [m for m in pool.map(lambda g: top_repo(index, g, task, size, ttl=6 * 3600), batch) if m]
            at += len(batch)
    return {"models": annotate(out), "cursor": str(at) if at < len(ranked) else None}
