"""Read the persisted four-field gold archive without executing gold queries."""
from __future__ import annotations

import gzip
import io
from .resource_guard import read_bounded
import hashlib
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DatabaseConfig, QAItem, repo_path
from .runners import QueryExecution


class GoldCacheError(ValueError):
    """A requested cached gold cannot be safely used for the current QA."""


@dataclass(frozen=True)
class CachedGold:
    execution: QueryExecution
    provenance: dict[str, Any]


class GoldResultCache:
    def __init__(self, directory: str | Path):
        self.directory = repo_path(directory).resolve()
        try:
            manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
            entries = manifest["entries"]
            if not isinstance(entries, list):
                raise ValueError("entries must be an array")
            self.entries = {}
            for entry in entries:
                key = (entry["package"], entry["qa_id"])
                if not all(isinstance(value, str) and value for value in key):
                    raise ValueError("invalid package/qa_id")
                if key in self.entries:
                    raise ValueError(f"duplicate cache entry: {key}")
                self.entries[key] = entry
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise GoldCacheError(f"Invalid gold cache manifest at {self.directory}: {exc}") from exc

    def load(self, database: DatabaseConfig, qa: QAItem) -> CachedGold:
        # Archive package keys are package directory names, not QA ID prefixes.
        package = database.package_path.name
        entry = self.entries.get((package, qa.id))
        if entry is None:
            raise GoldCacheError(f"Gold cache missing entry: {package}/{qa.id}")
        try:
            path = (self.directory / entry["file"]).resolve()
            if not path.is_relative_to(self.directory):
                raise ValueError("cache file is outside the cache directory")
            with path.open("rb") as source:
                raw = read_bounded(source)
            digest = hashlib.sha256(raw).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError("cache file SHA-256 mismatch")
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as source:
                value = json.loads(read_bounded(source).decode("utf-8"))
            if not isinstance(value, dict) or set(value) != {"qa_id", "Q", "A", "result"}:
                raise ValueError("cache must contain exactly qa_id, Q, A, result")
            if not all(isinstance(v, str) for v in value.values()):
                raise ValueError("all four cache fields must be strings")
            for field, current in (("qa_id", qa.id), ("Q", qa.question), ("A", qa.gold_query)):
                if value[field] != current:
                    raise ValueError(f"{field} mismatch with current QA (exact equality required)")
            if entry.get("result_sha256") is not None:
                if hashlib.sha256(value["result"].encode("utf-8")).hexdigest() != entry["result_sha256"]:
                    raise ValueError("result SHA-256 mismatch")
            if "evaluation_time" in entry and entry["evaluation_time"] != database.current_time:
                raise ValueError("evaluation_time mismatch with current database context")
        except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error) as exc:
            raise GoldCacheError(f"Invalid gold cache for {package}/{qa.id}: {exc}") from exc
        provenance = {
            "file": str(path), "sha256": digest,
            "source_report": entry.get("source_report"),
            "evaluation_time": entry.get("evaluation_time"),
            "executed_gold_query": entry.get("executed_gold_query"),
            "flags": entry.get("flags", []),
        }
        return CachedGold(
            QueryExecution(command=[], returncode=0, stdout=value["result"], stderr="",
                           original_query=qa.gold_query, evaluation_time=database.current_time),
            provenance,
        )

    def validate_selection(self, databases: dict[str, DatabaseConfig], qa_items: list[QAItem]) -> None:
        """Fail before model calls; keep only one result in memory at a time."""
        for qa in qa_items:
            self.load(databases[qa.database_id], qa)
