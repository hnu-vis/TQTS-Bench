"""Bound native query execution independently of method and database runtimes.

No SQL rewriting, truncation, or changes to matching semantics. Resource failures
return code 76 (distinct from query errors and code 124 deadlines).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, fields, is_dataclass
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from collections import OrderedDict
import functools
import threading

VERSION = "resource-guard-v1-20260924"
MIB = 1024 * 1024


class ResourceLimitExceeded(RuntimeError):
    pass


def retained_size(value, cutoff):
    seen = set()
    def walk(item):
        if id(item) in seen:
            return 0
        seen.add(id(item))
        size = sys.getsizeof(item)
        children = item.values() if isinstance(item, dict) else item if isinstance(item, (list, tuple)) else vars(item).values() if hasattr(item, '__dict__') else ()
        for child in children:
            size += walk(child)
            if size > cutoff:
                break
        return size
    return walk(value)


class ByteBoundCache:
    """Compatibility seam for method caches; count AND retained-byte bounded."""
    def __init__(self, max_size=4096):
        self.max_size = max_size
        self.limit = setting('TSDB_CACHE_BYTES', 128 * MIB)
        self.single = min(self.limit, setting('TSDB_CACHE_ENTRY_BYTES', 8 * MIB))
        self.data = OrderedDict()
        self.bytes = 0

    def get(self, key, default=None):
        item = self.data.pop(key, None)
        if item is None:
            return default
        self.data[key] = item
        return item[0]

    def set(self, key, value):
        old = self.data.pop(key, None)
        if old is not None:
            self.bytes -= old[1]
        size = retained_size((key, value), self.single)
        if size > self.single or self.max_size <= 0:
            return
        self.data[key] = (value, size)
        self.bytes += size
        while len(self.data) > self.max_size or self.bytes > self.limit:
            _, removed = self.data.popitem(last=False)
            self.bytes -= removed[1]

    def clear(self):
        self.data.clear()
        self.bytes = 0

    def __contains__(self, key):
        return key in self.data

    def __len__(self):
        return len(self.data)


def byte_lru_cache(maxsize=4096):
    def decorate(fn):
        cache, mutex = ByteBoundCache(maxsize), threading.Lock()
        @functools.wraps(fn)
        def call(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            sentinel = object()
            with mutex:
                hit = cache.get(key, sentinel)
            if hit is not sentinel:
                return hit
            result = fn(*args, **kwargs)
            with mutex:
                cache.set(key, result)
            return result
        call.cache_clear = cache.clear
        return call
    return decorate


def enabled():
    return os.environ.get("TSDB_RESOURCE_GUARD", "1") != "0"


def in_worker():
    return os.environ.get("TSDB_RESOURCE_GUARD_CHILD") == "1"


def setting(name, default, minimum=1):
    value = int(os.environ.get(name, default))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def response_limit():
    return setting("TSDB_MAX_RESPONSE_BYTES", 64 * MIB)


def memory_admission():
    """Reserve headroom; this is admission control, not a replacement for RLIMIT."""
    try:
        values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(values['MemAvailable'].split()[0]) * 1024
        if available < setting('TSDB_HOST_RESERVE_BYTES', 64 * 1024 * MIB):
            return False
        total = 0
        registry = Path(tempfile.gettempdir()) / f'tsdb-resource-guard-{os.getuid()}' / 'rss'
        for path in registry.glob('*.json'):
            try:
                item = json.loads(path.read_text())
                if time.time() - item['at'] > 5:
                    continue
                stat = Path('/proc', str(item['pid']), 'stat').read_text().split(') ', 1)[1].split()
                if stat[19] == item['start']:
                    total += item['rss']
            except (OSError, ValueError, KeyError):
                continue
        return total < setting('TSDB_TASK_TOTAL_ADMISSION_BYTES', 48 * 1024 * MIB)
    except (OSError, ValueError, KeyError):
        return False


def read_bounded(stream, limit=None):
    if not enabled():  # Explicit opt-out for legacy in-process mock tests only.
        return stream.read()
    limit = response_limit() if limit is None else limit
    output = io.BytesIO()
    reader = getattr(stream, "read1", None) or stream.read
    while True:
        chunk = reader(min(64 * 1024, limit - output.tell() + 1))
        if not chunk:
            return output.getvalue()
        if output.tell() + len(chunk) > limit:
            raise ResourceLimitExceeded(f"response_too_large: byte limit {limit}")
        output.write(chunk)


def check_text(text):
    # Avoid constructing a second full UTF-8 buffer just to check its size.
    limit = response_limit()
    if len(text) > limit:
        raise ResourceLimitExceeded(f"result_too_large: character count exceeds {limit}")
    size = 0
    for i in range(0, len(text), 64 * 1024):
        size += len(text[i:i + 64 * 1024].encode("utf-8"))
        if size > limit:
            raise ResourceLimitExceeded(f"result_too_large: byte limit {limit}")


def pack_policy(value):
    # JSON otherwise silently strips the metadata of these str subclasses.
    if isinstance(value, str):
        from .results import _SourceCell, _TemporalCell
        if isinstance(value, _SourceCell):
            return {"source_cell": [str(value), value.source_text]}
        if isinstance(value, _TemporalCell):
            return {"temporal_cell": value.epoch_ns}
        return value
    if is_dataclass(value):
        return {"dataclass": type(value).__module__ + ":" + type(value).__name__,
                "fields": {f.name: pack_policy(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, tuple):
        return {"tuple": [pack_policy(v) for v in value]}
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    if isinstance(value, dict):
        return {k: pack_policy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [pack_policy(v) for v in value]
    return value


def unpack_policy(value):
    if isinstance(value, list):
        return [unpack_policy(v) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"source_cell"}:
        from .results import _SourceCell
        return _SourceCell(*value["source_cell"])
    if set(value) == {"temporal_cell"}:
        from .results import _TemporalCell
        return _TemporalCell(value["temporal_cell"])
    if set(value) == {"tuple"}:
        return tuple(unpack_policy(v) for v in value["tuple"])
    if set(value) == {"decimal"}:
        return Decimal(value["decimal"])
    if set(value) == {"dataclass", "fields"}:
        import importlib
        module, name = value["dataclass"].split(":")
        if module not in {"tsdb_benchmark.results", "tsdb_benchmark.tabular_reshape",
                          "tsdb_benchmark.pivot_equivalence", "tsdb_benchmark.selected_pivot"}:
            raise ValueError("Unexpected policy type")
        cls = getattr(importlib.import_module(module), name)
        if not is_dataclass(cls):
            raise ValueError("Unexpected policy class")
        return cls(**{k: unpack_policy(v) for k, v in value["fields"].items()})
    return {k: unpack_policy(v) for k, v in value.items()}


@contextmanager
def query_slot(total_deadline=None):
    folder = Path(tempfile.gettempdir()) / f"tsdb-resource-guard-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    deadline = time.monotonic() + setting("TSDB_SLOT_WAIT_SECONDS", 180)
    if total_deadline is not None:
        deadline = min(deadline, total_deadline)
    count = setting("TSDB_QUERY_SLOTS", 4)
    handle = None
    try:
        while handle is None:
            for i in range(count if memory_admission() else 0):
                candidate = (folder / f"query-{i}.lock").open("a")
                try:
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    candidate.close()
                else:
                    handle = candidate
                    break
            if handle is None:
                if time.monotonic() >= deadline:
                    raise ResourceLimitExceeded("resource_busy: global query admission timed out")
                time.sleep(0.1)
        yield
    finally:
        if handle is not None:
            handle.close()


def _kill_group(process):
    # The new session is exclusively this worker and its descendants.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def isolated(action, payload, timeout):
    """Bound both computation and IPC; never return partial successful output."""
    deadline = time.monotonic() + float(timeout)
    code_root = str(Path(__file__).resolve().parents[1])
    memory = setting("TSDB_QUERY_MEMORY_BYTES", 2 * 1024 * MIB)
    result_limit = response_limit() * 6 + MIB  # Worst-case JSON escaping.
    env = {**os.environ, "TSDB_RESOURCE_GUARD_CHILD": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "GOMAXPROCS": "2", "GOMEMLIMIT": "256MiB"}
    # Apply limits before importing the evaluator or method dependencies.
    bootstrap = (
        "import resource,sys; "
        f"resource.setrlimit(resource.RLIMIT_AS,({memory},{memory})); "
        f"resource.setrlimit(resource.RLIMIT_FSIZE,({result_limit},{result_limit})); "
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
        f"sys.path.insert(0,{code_root!r}); "
        "from tsdb_benchmark.resource_guard import worker_main; worker_main()"
    )
    with query_slot(deadline), tempfile.TemporaryDirectory(prefix="tsdb-guard-") as directory:
        root = Path(directory)
        incoming, outgoing, errors = root / "in.json", root / "out.json", root / "stderr"
        with incoming.open("w", encoding="utf-8") as f:
            json.dump({"action": action, "payload": payload}, f, ensure_ascii=False, default=str)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"deadline_exceeded: {action} wall-clock limit {timeout}s")
        with incoming.open("rb") as src, outgoing.open("wb") as dst, errors.open("wb") as err:
            process = subprocess.Popen([sys.executable, "-c", bootstrap], stdin=src,
                                       stdout=dst, stderr=err, env=env, start_new_session=True)
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"deadline_exceeded: {action} wall-clock limit {timeout}s")
            finally:
                _kill_group(process)
        if process.returncode:
            raise ResourceLimitExceeded(f"worker_failed: {action} exit {process.returncode}; memory budget {memory}")
        if outgoing.stat().st_size > result_limit:
            raise ResourceLimitExceeded("result_too_large: worker IPC exceeded budget")
        with outgoing.open(encoding="utf-8") as f:
            response = json.load(f)
        if response.get("error"):
            raise ResourceLimitExceeded(response["error"])
        return response["result"]


def execute_query(database, query, evaluation_time, timeout):
    from .runners import QueryExecution
    from .config import ROOT
    timeout = min(timeout, setting('TSDB_QUERY_SECONDS', 180))
    try:
        result = isolated("query", {"database": asdict(database), "query": query,
                          "evaluation_time": evaluation_time, "timeout": timeout,
                          "repo_root": str(ROOT)}, timeout)
        return QueryExecution(**result)
    except TimeoutError as exc:
        return QueryExecution([VERSION], 124, "", str(exc), original_query=query,
                              evaluation_time=evaluation_time)
    except (ResourceLimitExceeded, MemoryError) as exc:
        return QueryExecution([VERSION], 76, "", "resource_limit: " + str(exc),
                              original_query=query, evaluation_time=evaluation_time)


def worker_main():
    try:
        request = json.load(sys.stdin)
        payload = request["payload"]
        if request["action"] == "query":
            from . import config
            config.ROOT = Path(payload["repo_root"])
            from .config import DatabaseConfig
            from .runners import QueryRunner
            database = payload["database"]
            database["package_path"] = Path(database["package_path"])
            result = QueryRunner(DatabaseConfig(**database), timeout=payload["timeout"]).execute(
                payload["query"], evaluation_time=payload["evaluation_time"])
            check_text(result.stdout)
            # Errors cannot bypass the response budget either.
            check_text(result.stderr)
            result = asdict(result)
        elif request["action"] == "compare":
            from .results import compare_outputs
            result = compare_outputs(payload["gold"], payload["generated"], unpack_policy(payload["policy"]))
        else:
            raise ValueError("Unknown guard action")
        response = {"result": result, "guard_version": VERSION}
    except MemoryError:
        response = {"error": "memory_limit: query/parse/compare address-space budget exceeded"}
    except ResourceLimitExceeded as exc:
        response = {"error": str(exc)}
    json.dump(response, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    worker_main()
