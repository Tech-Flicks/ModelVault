"""The download queue.

Each job is one quant with everything it needs. A file is fetched in fixed-size chunks into
`<models>/.modelvault/partial`, checked along the way against the SHA-256 Hugging Face publishes, and
only then renamed into place, so anything visible in the models folder is a finished file.

Two engines share the same partial file, so either can continue what the other started:

* Xet: Hugging Face's own protocol, through their `hf_xet` library.
* HTTP: parallel range requests against the normal download URL.
"""

import hashlib
import json
import logging
import os
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote

import httpx2
from fastapi import HTTPException
from huggingface_hub.file_download import get_hf_file_metadata
from huggingface_hub.utils import HfHubHTTPError

from . import alerts, config, db, hub, quants

log = logging.getLogger("modelvault.downloads")

CHUNK = 8 * 1024 * 1024  # also the most each connection has to repeat after a pause or restart
RESERVE = 1024**3  # never fill the volume to the last byte
RETRIES = 6
MAX_WAIT = 30 * 86400  # how far ahead a download can be scheduled
ACTIVE = ("queued", "downloading", "verifying", "paused")


class Stopped(Exception):
    """The job was paused, cancelled, or the server is shutting down."""


class DownloadError(Exception):
    """A problem worth showing to the user as it is."""


class Bucket:
    """Shared speed limit across every job and connection."""

    def __init__(self):
        self.rate = 0.0  # bytes per second, 0 = unlimited
        self.free_at = 0.0
        self.lock = threading.Lock()

    def wait(self, n: int, stop: threading.Event) -> None:
        if not self.rate:
            return
        with self.lock:
            now = time.monotonic()
            self.free_at = max(self.free_at, now) + n / self.rate
            delay = self.free_at - now
        stop.wait(delay)


class Partial:
    """An unfinished file plus a note of which chunks are already on disk."""

    def __init__(self, path: Path, size: int, identity: str):
        self.path, self.size, self.identity = path, size, identity
        self.note = path.with_suffix(".json")
        self.count = max(1, -(-size // CHUNK))
        self.lock = threading.Lock()
        self.added = threading.Condition(self.lock)
        self.done: set[int] = set()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            saved = json.loads(self.note.read_text())
            if saved["identity"] == identity and saved["size"] == size and path.exists():
                self.done = set(saved["done"])
        except (OSError, ValueError, KeyError):
            pass
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        os.ftruncate(self.fd, size)

    def bounds(self, i: int) -> tuple[int, int]:
        return i * CHUNK, min(self.size, (i + 1) * CHUNK)

    def write(self, offset: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            n = os.pwrite(self.fd, view, offset)
            view, offset = view[n:], offset + n

    def mark(self, i: int) -> None:
        with self.lock:
            self.done.add(i)
            tmp = self.note.with_suffix(".tmp")
            tmp.write_text(json.dumps({"identity": self.identity, "size": self.size, "done": sorted(self.done)}))
            tmp.replace(self.note)
            self.added.notify_all()

    def wait_for(self, i: int, timeout: float) -> bool:
        with self.lock:
            return self.added.wait_for(lambda: i in self.done, timeout)

    def missing(self) -> list[int]:
        with self.lock:
            return [i for i in range(self.count) if i not in self.done]

    def done_bytes(self) -> int:
        with self.lock:
            return sum(b - a for a, b in map(self.bounds, self.done))

    def close(self) -> None:
        os.close(self.fd)

    def discard(self) -> None:
        self.path.unlink(missing_ok=True)
        self.note.unlink(missing_ok=True)


def sha256_file(path: Path, stop: threading.Event | None = None, progress=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            if stop and stop.is_set():
                raise Stopped
            h.update(block)
            if progress:
                progress(len(block))
    return h.hexdigest()


def same_text(path: Path, f: dict) -> bool:
    """Whether a small file without a SHA-256 is this version. Git's hash is all that is published for those."""
    if f["sha256"] or not f.get("blob"):
        return True
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == f["blob"]


class Checksum:
    """Hashes a partial file in order while it is still downloading.

    Fresh chunks are still in memory then. Reading a large file back once it is complete can take
    longer than the download, because by that time it has to come from the disk.
    """

    def __init__(self, task: "Task", part: Partial):
        self.task, self.part = task, part
        self.hash = hashlib.sha256()
        self.halt = threading.Event()
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._work, name=f"checksum-{task.id}", daemon=True)
        self.thread.start()

    def _work(self) -> None:
        try:
            for i in range(self.part.count):
                while not self.part.wait_for(i, 0.5):
                    if self.halt.is_set():
                        return
                offset, end = self.part.bounds(i)
                while offset < end:
                    if self.halt.is_set():
                        return
                    block = os.pread(self.part.fd, end - offset, offset)
                    if not block:
                        raise OSError("the partial file is shorter than expected")
                    self.hash.update(block)
                    offset += len(block)
                    self.task.checked += len(block)
        except Exception as e:
            self.error = e

    def result(self) -> str:
        """Call once every chunk is on disk."""
        while self.thread.is_alive():
            if self.task.stop.is_set():
                raise Stopped
            self.thread.join(0.1)
        if self.error:
            raise self.error
        return self.hash.hexdigest()

    def close(self) -> None:
        self.halt.set()
        self.thread.join()  # it must not read from a closed file


class Task:
    """A running job: its stop switch and its live numbers."""

    def __init__(self, job: dict):
        self.id = job["id"]
        self.job = job
        self.files = json.loads(job["files"])
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.finished_bytes = 0  # files already in place
        self.current = 0  # bytes of the file in progress
        self.file = ""
        self.checked = 0  # bytes of that file already hashed
        self.samples: deque[tuple[float, int]] = deque(maxlen=40)
        self.received = 0
        self.engine = None
        self.saved_at = 0.0

    def receive(self, n: int) -> None:
        with self.lock:
            self.current += n
            self.received += n
            now = time.monotonic()
            if not self.samples or now - self.samples[-1][0] > 0.25:
                self.samples.append((now, self.received))

    @property
    def done_bytes(self) -> int:
        return min(self.job["total_bytes"], self.finished_bytes + self.current)

    def speed(self) -> float:
        with self.lock:
            now = time.monotonic()
            recent = [s for s in self.samples if now - s[0] < 6]
            if len(recent) < 2:
                return 0.0
            return (self.received - recent[0][1]) / max(now - recent[0][0], 0.001)


class Manager:
    def __init__(self):
        self.tasks: dict[int, Task] = {}
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.library_changed = threading.Event()  # set when models may have come or gone
        self.closing = False
        self.bucket = Bucket()
        self.path_locks: dict[str, threading.Lock] = {}
        self.thread: threading.Thread | None = None

    # Lifecycle -----------------------------------------------------------------------------------

    def start(self) -> None:
        self.closing = False
        # Anything that was running when the container stopped carries on.
        db.run("UPDATE jobs SET status = 'queued' WHERE status IN ('downloading', 'verifying')")
        self.thread = threading.Thread(target=self._schedule, name="scheduler", daemon=True)
        self.thread.start()
        self.wake.set()

    def shutdown(self) -> None:
        self.closing = True
        with self.lock:
            tasks = list(self.tasks.values())
        for t in tasks:
            t.stop.set()
        self.wake.set()
        if self.thread:
            self.thread.join(5)
        deadline = time.monotonic() + 8
        while self.tasks and time.monotonic() < deadline:
            time.sleep(0.05)

    def _schedule(self) -> None:
        while not self.closing:
            self.wake.wait(5)
            self.wake.clear()
            try:
                self._fill()
            except Exception:
                log.exception("scheduler")

    def _fill(self) -> None:
        settings = db.get_settings()
        self.bucket.rate = float(settings["speed_limit_mbps"]) * 1_000_000
        with self.lock:
            while not self.closing and len(self.tasks) < settings["max_active"]:
                running = list(self.tasks)
                job = db.one(
                    f"SELECT * FROM jobs WHERE status = 'queued' AND id NOT IN ({','.join('?' * len(running))})"
                    " AND (start_at IS NULL OR start_at <= ?) ORDER BY id LIMIT 1",
                    (*running, time.time()),
                )
                if not job:
                    return
                task = Task(job)
                self.tasks[job["id"]] = task
                self._set(job["id"], status="downloading", error=None, start_at=None)
                threading.Thread(target=self._run, args=(task,), name=f"job-{job['id']}", daemon=True).start()

    @staticmethod
    def _set(job_id: int, **fields) -> None:
        db.run(f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", (*fields.values(), job_id))

    # Queue operations ----------------------------------------------------------------------------

    def add(
        self, repo: str, revision: str, keys: list[str], companions: list[str] | None, username: str, start_at: float | None = None
    ) -> list[int]:
        check_start(start_at)
        info = hub.model(repo, revision)
        if not info["variants"]:
            raise HTTPException(422, "This repository has no GGUF or safetensors files to download.")
        extra_keys = info["default_companions"] if companions is None else companions
        by_key = {v["key"]: v for v in info["variants"]}
        extra_by_key = {c["key"]: c for c in info["companions"]}
        if missing := [k for k in (*keys, *extra_keys) if k not in by_key and k not in extra_by_key]:
            raise HTTPException(404, f"{missing[0]} is no longer in this repository. Reload the page.")
        extras = [f for k in extra_keys if k in extra_by_key for f in extra_by_key[k]["files"]]
        # Where quants need a table as one of their parts, it is saved under that part's name.
        table = None
        if any(v.get("table_part") for v in info["variants"]):
            tables = {c["key"]: c["files"][0] for c in info["companions"] if c["kind"] == "table"}
            chosen = next(k for k in (*extra_keys, *info["default_companions"]) if k in tables)
            table = tables[chosen]
            extras = [f for f in extras if f["path"] not in tables]

        can_link = links_work()
        waiting, planned = self._waiting(can_link)
        plans, needed = [], 0
        for key in keys:
            v = by_key.get(key) or extra_by_key[key]
            if not v["complete"]:
                raise HTTPException(
                    422, f"{v['name']} is missing parts on Hugging Face ({v.get('weights', len(v['files']))} of {v['shards']} uploaded)."
                )
            parts = v["files"]
            if v.get("table_part"):
                parts = [*parts, {**table, "path": v["table_part"], "source": table["path"]}]
                parts.sort(key=lambda f: f["path"])
            # Projectors, draft heads and tables are for llama.cpp.
            files = list({f["path"]: f for f in [*parts, *(extras if v["format"] == "gguf" else [])]}.values())
            for f in files:
                content = stored_once(repo, f, can_link)
                if content not in planned and not self._in_place(repo, f) and not (can_link and self._twin(repo, f)):
                    needed += f["size"]
                planned.add(content)
            plans.append((v["label"], files))

        free = shutil.disk_usage(config.MODELS_DIR).free - RESERVE - waiting
        if needed > free:
            raise HTTPException(
                409, f"Not enough space: this needs {needed / 1e9:.1f} GB and {max(0, free) / 1e9:.1f} GB is available."
            )

        ids = []
        with db.transaction() as conn:
            open_jobs = conn.execute(
                "SELECT label, files FROM jobs WHERE repo = ? AND status IN ('queued','downloading','verifying','paused')", (repo,)
            ).fetchall()
            busy = {json.loads(j["files"])[0]["path"] for j in open_jobs}
            for label, files in plans:
                if files[0]["path"] in busy:
                    continue
                cur = conn.execute(
                    "INSERT INTO jobs (repo, revision, label, logo_org, files, status, total_bytes, username, created_at, start_at)"
                    " VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
                    # Pin the commit so every shard comes from the same upload.
                    (repo, info["sha"] or revision, label, info["logo_org"], json.dumps(files),
                     sum(f["size"] for f in files), username, time.time(), start_at),
                )
                ids.append(cur.lastrowid)
        if not ids:
            raise HTTPException(409, "This is already in the download queue.")
        self.wake.set()
        return ids

    def _waiting(self, can_link: bool) -> tuple[int, set[str]]:
        """Bytes the queue still has to write, and the content it is going to bring."""
        total, coming = 0, set()
        for j in db.all(
            "SELECT repo, files, total_bytes, done_bytes FROM jobs WHERE status IN ('queued', 'downloading', 'verifying') ORDER BY id"
        ):
            left = j["total_bytes"] - j["done_bytes"]
            for f in json.loads(j["files"]):
                content = stored_once(j["repo"], f, can_link)
                if not self._in_place(j["repo"], f) and (content in coming or (can_link and self._twin(j["repo"], f))):
                    left -= f["size"]
                coming.add(content)
            total += max(0, left)
        return total, coming

    def _job(self, job_id: int) -> dict:
        job = db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not job:
            raise HTTPException(404, "That download no longer exists.")
        return job

    def _halt(self, job_id: int) -> None:
        with self.lock:
            task = self.tasks.get(job_id)
        if task:
            task.stop.set()

    def pause(self, job_id: int) -> None:
        with self.lock:
            if self._job(job_id)["status"] in ("queued", "downloading", "verifying"):
                self._set(job_id, status="paused", start_at=None)
                self._halt(job_id)

    def resume(self, job_id: int) -> None:
        with self.lock:
            # A queued job can be waiting for its start time. Resuming it starts it now.
            if self._job(job_id)["status"] in ("queued", "paused", "failed", "cancelled"):
                self._set(job_id, status="queued", error=None, finished_at=None, start_at=None)
        self.wake.set()

    def schedule(self, job_id: int, start_at: float) -> None:
        """Hold an unfinished download until a set time. What it already has stays on disk."""
        check_start(start_at)
        with self.lock:
            if self._job(job_id)["status"] not in ACTIVE:
                raise HTTPException(409, "This download is no longer waiting or running.")
            self._set(job_id, status="queued", start_at=start_at)
            self._halt(job_id)
        self.wake.set()

    def cancel(self, job_id: int) -> None:
        with self.lock:
            job = self._job(job_id)
            if job["status"] == "completed":
                return
            self._set(job_id, status="cancelled", finished_at=time.time(), done_bytes=0)
            self._halt(job_id)
            if job_id not in self.tasks:
                self._discard(job_id)

    def remove(self, job_id: int) -> None:
        with self.lock:
            if self._job(job_id)["status"] in ACTIVE:
                raise HTTPException(409, "Cancel this download before removing it.")
            if job_id not in self.tasks:
                self._discard(job_id)
            db.run("DELETE FROM jobs WHERE id = ?", (job_id,))

    def clear_finished(self) -> None:
        for job in db.all("SELECT id FROM jobs WHERE status IN ('completed', 'cancelled')"):
            self.remove(job["id"])

    @staticmethod
    def _discard(job_id: int) -> None:
        shutil.rmtree(config.PARTIAL_DIR / str(job_id), ignore_errors=True)

    def list(self) -> list[dict]:
        return [self._view(job) for job in db.all("SELECT * FROM jobs ORDER BY id DESC LIMIT 200")]

    def get(self, job_id: int) -> dict:
        return self._view(self._job(job_id))

    def _view(self, job: dict) -> dict:
        files = json.loads(job.pop("files"))
        job["files"] = [{"path": f["path"], "size": f["size"]} for f in files]
        with self.lock:
            task = self.tasks.get(job["id"])
        job["speed"] = 0
        if job["start_at"] and job["start_at"] <= time.time():
            job["start_at"] = None  # due, so it only waits for a free slot
        if task and job["status"] in ("downloading", "verifying"):
            job.update(done_bytes=task.done_bytes, speed=task.speed(), file=task.file, engine=task.engine)
            if job["status"] == "verifying":
                job["checked_bytes"] = task.checked
        return job

    def busy_paths(self) -> set[str]:
        """Library paths an unfinished job is going to write."""
        jobs = db.all(f"SELECT repo, files FROM jobs WHERE status IN ({','.join('?' * len(ACTIVE))})", ACTIVE)
        return {f"{j['repo']}/{f['path']}" for j in jobs for f in json.loads(j["files"])}

    # Running a job -------------------------------------------------------------------------------

    def _run(self, task: Task) -> None:
        try:
            for i, f in enumerate(task.files):
                self._file(task, i, f)
                task.finished_bytes += f["size"]
                task.current = 0
            with self.lock:
                if task.stop.is_set():
                    raise Stopped
                self._set(task.id, status="completed", done_bytes=task.job["total_bytes"], finished_at=time.time(), engine=task.engine)
            alerts.download_finished(task.job)
            self._discard(task.id)
        except Stopped:
            self._set(task.id, done_bytes=task.done_bytes)
        except Exception as e:
            if task.stop.is_set():
                self._set(task.id, done_bytes=task.done_bytes)
            else:
                log.exception("download %s failed", task.id)
                self._set(task.id, status="failed", error=explain(e), done_bytes=task.done_bytes, finished_at=time.time())
                alerts.download_failed(task.job, explain(e))
        finally:
            with self.lock:
                try:
                    job = db.one("SELECT status FROM jobs WHERE id = ?", (task.id,))
                    if not job or job["status"] == "cancelled":
                        self._discard(task.id)
                finally:
                    self.tasks.pop(task.id, None)  # or this slot would stay taken until a restart
            self.wake.set()
            self.library_changed.set()

    @staticmethod
    def _in_place(repo: str, f: dict) -> bool:
        """Cheap check used for planning: right size, and not known to be another version."""
        target = config.MODELS_DIR / repo / f["path"]
        if not target.is_file() or target.stat().st_size != f["size"]:
            return False
        if not same_text(target, f):
            return False
        known = db.one("SELECT sha256 FROM files WHERE path = ?", (f"{repo}/{f['path']}",))
        return not (known and f["sha256"] and known["sha256"] != f["sha256"])

    @staticmethod
    def _twin(repo: str, f: dict) -> Path | None:
        """The same table, already on the volume for another quant."""
        if not f.get("source") or not f["sha256"]:
            return None
        rel = f"{repo}/{f['path']}"
        for r in db.all("SELECT path FROM files WHERE repo = ? AND sha256 = ? AND path != ?", (repo, f["sha256"], rel)):
            path = config.MODELS_DIR / r["path"]
            if path.is_file() and path.stat().st_size == f["size"]:
                return path
        return None

    def _link(self, task: Task, twin: Path, target: Path) -> bool:
        tmp = config.PARTIAL_DIR / str(task.id) / "link"
        try:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.unlink(missing_ok=True)
            os.link(twin, tmp)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(target)
            tmp.unlink(missing_ok=True)  # replacing a link to the same file leaves both names
            return True
        except OSError as e:
            log.warning("could not link %s, downloading it again: %s", target, e)
            return False

    def _file(self, task: Task, index: int, f: dict) -> None:
        repo, rel = task.job["repo"], f"{task.job['repo']}/{f['path']}"
        target = config.MODELS_DIR / rel
        task.file, task.current, task.checked = f["path"], 0, 0
        with self.lock:
            path_lock = self.path_locks.setdefault(f"{repo}/{f.get('source') or f['path']}", threading.Lock())
        # Two quants can share a projector or a table: the second job waits, then finds it.
        while not path_lock.acquire(timeout=0.5):
            if task.stop.is_set():
                raise Stopped
        try:
            if self._in_place(repo, f):
                known = db.one("SELECT sha256 FROM files WHERE path = ?", (rel,))
                if known or not f["sha256"] or self._verify(task, target, f):
                    if not known:
                        self._record(task, rel, f)
                    return
            if (twin := self._twin(repo, f)) and self._link(task, twin, target):
                self._record(task, rel, f)
                return
            part = Partial(config.PARTIAL_DIR / str(task.id) / f"{index}.part", f["size"], f["sha256"] or task.job["revision"])
            checksum = Checksum(task, part) if f["sha256"] else None
            matches = True
            try:
                task.current = part.done_bytes()
                if part.missing():
                    self._fetch(task, f, part)
                if checksum:
                    self._phase(task, "verifying")
                os.fsync(part.fd)
                if checksum:
                    matches = checksum.result() == f["sha256"]
                    self._phase(task, "downloading")
                else:
                    matches = same_text(part.path, f)
            finally:
                if checksum:
                    checksum.close()
                part.close()
            if not matches:
                part.discard()
                raise DownloadError("The file did not match Hugging Face's checksum, so it was thrown away. Retry the download.")
            target.parent.mkdir(parents=True, exist_ok=True)
            part.path.replace(target)
            part.note.unlink(missing_ok=True)
            self._record(task, rel, f)
        finally:
            path_lock.release()

    def _verify(self, task: Task, path: Path, f: dict) -> bool:
        """Check a file that was already in the library folder."""
        self._phase(task, "verifying")
        task.checked = 0

        def step(n):
            task.checked += n

        ok = sha256_file(path, task.stop, step) == f["sha256"]
        self._phase(task, "downloading")
        return ok

    def _phase(self, task: Task, status: str) -> None:
        # Pause and cancel write the status too, and theirs must win.
        with self.lock:
            if task.stop.is_set():
                raise Stopped
            self._set(task.id, status=status)

    @staticmethod
    def _record(task: Task, rel: str, f: dict) -> None:
        now = time.time()
        db.run(
            "INSERT OR REPLACE INTO files (path, repo, remote_path, revision, size, sha256, logo_org, downloaded_at, verified_at, blob)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rel, task.job["repo"], f.get("source") or f["path"], task.job["revision"], f["size"], f["sha256"], task.job["logo_org"],
             now, now if f["sha256"] else None, f.get("blob")),
        )

    def _fetch(self, task: Task, f: dict, part: Partial) -> None:
        url = f"{config.HF_ENDPOINT}/{task.job['repo']}/resolve/{task.job['revision']}/{quote(f.get('source') or f['path'])}"
        settings = db.get_settings()
        failures = 0
        use_xet = settings["engine"] == "auto"
        while part.missing():
            if task.stop.is_set():
                raise Stopped
            before = len(part.done)
            try:
                meta = get_hf_file_metadata(url, token=db.hf_token() or False, endpoint=config.HF_ENDPOINT)
                if meta.size is not None and meta.size != f["size"]:
                    raise DownloadError("The file changed on Hugging Face. Remove this download and start it again.")
                if use_xet and meta.xet_file_data:
                    task.engine = "xet"
                    self._fetch_xet(task, part, meta)
                else:
                    task.engine = "http"
                    self._fetch_http(task, part, meta.location, int(settings["connections"]))
            except (Stopped, DownloadError):
                raise
            except Exception as e:
                if task.stop.is_set():
                    raise Stopped
                if isinstance(e, HfHubHTTPError) and e.response is not None and e.response.status_code in (401, 403, 404):
                    raise
                if isinstance(e, OSError) and e.errno in (28, 122):  # disk full, quota reached
                    raise
                failures = 1 if len(part.done) > before else failures + 1
                log.warning("job %s %s via %s: %s", task.id, f["path"], task.engine, e)
                if task.engine == "xet" and failures >= 2:
                    use_xet = False  # some networks block the Xet hosts, plain HTTPS still works
                if failures >= RETRIES:
                    raise
                task.stop.wait(min(30, 2**failures))
            finally:
                # Chunks that were cut off do not count.
                task.current = part.done_bytes()
                self._set(task.id, done_bytes=task.done_bytes)

    def _checkpoint(self, task: Task) -> None:
        now = time.monotonic()
        if now - task.saved_at > 5:
            task.saved_at = now
            self._set(task.id, done_bytes=task.done_bytes)

    def _fetch_xet(self, task: Task, part: Partial, meta) -> None:
        from hf_xet import XetFileInfo
        from huggingface_hub.utils import build_hf_headers
        from huggingface_hub.utils._xet import get_xet_session, refresh_xet_connection_info, xet_headers_without_auth

        headers = build_hf_headers(token=db.hf_token() or False, library_name="modelvault", library_version=config.VERSION)
        conn = refresh_xet_connection_info(file_data=meta.xet_file_data, headers=headers)
        group = get_xet_session().new_download_stream_group(
            endpoint=conn.endpoint,
            token=conn.access_token,
            token_expiry_unix_secs=conn.expiration_unix_epoch,
            token_refresh_url=meta.xet_file_data.refresh_route,
            token_refresh_headers=headers,
            custom_headers=xet_headers_without_auth(headers),
        )
        try:
            for first, last in runs(part.missing()):
                start, end = part.bounds(first)[0], part.bounds(last)[1]
                stream = group.download_stream(XetFileInfo(meta.xet_file_data.file_hash, part.size), start=start, end=end)
                offset, chunk = start, first
                for data in stream:
                    if task.stop.is_set():
                        stream.cancel()
                        raise Stopped
                    part.write(offset, data)
                    offset += len(data)
                    task.receive(len(data))
                    while chunk <= last and offset >= part.bounds(chunk)[1]:
                        part.mark(chunk)
                        chunk += 1
                        self._checkpoint(task)
                    self.bucket.wait(len(data), task.stop)
                if offset != end:
                    raise ConnectionError("the Xet stream ended early")
        except BaseException:
            group.abort()
            raise

    def _fetch_http(self, task: Task, part: Partial, location: str, connections: int) -> None:
        todo = deque(part.missing())
        errors: list[Exception] = []
        halt = threading.Event()
        # The signed CDN link must not receive the Hugging Face token.
        headers = hub.auth_headers() if location.startswith(config.HF_ENDPOINT + "/") else {}

        def worker(client: httpx2.Client) -> None:
            while not halt.is_set() and not task.stop.is_set():
                try:
                    i = todo.popleft()
                except IndexError:
                    return
                start, end = part.bounds(i)
                offset = start
                if start == end:  # empty file
                    part.mark(i)
                    continue
                try:
                    with client.stream("GET", location, headers={**headers, "range": f"bytes={start}-{end - 1}"}) as r:
                        r.raise_for_status()
                        if r.status_code != 206 and (start, end) != (0, part.size):
                            raise ConnectionError("the server ignored the range request")
                        for data in r.iter_raw(256 * 1024):
                            if halt.is_set() or task.stop.is_set():
                                return
                            if offset + len(data) > end:
                                raise ConnectionError("the server sent more than was asked for")
                            part.write(offset, data)
                            offset += len(data)
                            task.receive(len(data))
                            self.bucket.wait(len(data), task.stop)
                    if offset != end:
                        raise ConnectionError("the connection closed early")
                    part.mark(i)
                    self._checkpoint(task)
                except Exception as e:
                    errors.append(e)
                    halt.set()
                    return

        limits = httpx2.Limits(max_connections=connections, max_keepalive_connections=connections)
        with httpx2.Client(
            timeout=httpx2.Timeout(60, connect=15), limits=limits, follow_redirects=True, headers={"accept-encoding": "identity"}
        ) as client:
            threads = [
                threading.Thread(target=worker, args=(client,), daemon=True) for _ in range(max(1, min(connections, len(todo))))
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        if task.stop.is_set():
            raise Stopped
        if errors:
            raise errors[0]


def stored_once(repo: str, f: dict, can_link: bool) -> str:
    """Files with the same answer take up space only once."""
    return f"{repo}/{(can_link and f.get('source')) or f['path']}"


def links_work() -> bool:
    """Whether the models volume supports hard links. Some network shares do not."""
    a, b = (config.PARTIAL_DIR / f"link-{threading.get_ident()}-{n}" for n in "ab")
    try:
        config.PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
        a.touch()
        os.link(a, b)
        return True
    except OSError:
        return False
    finally:
        for p in (a, b):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def check_start(start_at: float | None) -> None:
    if start_at and start_at > time.time() + MAX_WAIT:
        raise HTTPException(422, "Choose a start time within the next 30 days.")


def runs(indexes: list[int]) -> list[tuple[int, int]]:
    """[0, 1, 2, 5, 6] becomes [(0, 2), (5, 6)]."""
    out: list[tuple[int, int]] = []
    for i in indexes:
        if out and out[-1][1] == i - 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def explain(e: Exception) -> str:
    if isinstance(e, DownloadError):
        return str(e)
    if isinstance(e, HfHubHTTPError) and e.response is not None:
        code = e.response.status_code
        if code in (401, 403):
            return "Hugging Face refused access. Accept the model's terms on its page, and add your access token in Settings."
        if code == 404:
            return "This file is no longer on Hugging Face."
        if code == 429:
            return "Hugging Face is rate limiting this server. Add an access token in Settings, then retry."
    if isinstance(e, OSError) and e.errno in (28, 122):
        return "The models volume is full. Free some space, then retry. The download continues where it stopped."
    if isinstance(e, PermissionError):
        return "ModelVault may not write to the models folder. Check PUID and PGID against the folder's owner on the NAS."
    return f"The connection kept failing ({type(e).__name__}). Retry to continue where it stopped."


manager = Manager()
