from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .manifest import load_manifest


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DatabaseConfig:
    id: str
    package_path: Path
    domain: str
    schema_model: str
    query_language: str
    model_context: dict[str, Any]
    runner: dict[str, Any]

    @classmethod
    def from_manifest(cls, manifest: dict[str, Any], package_path: Path) -> "DatabaseConfig":
        package = manifest["package"]
        return cls(
            id=package["id"],
            package_path=package_path,
            domain=package["domain"],
            schema_model=package["schema_model"],
            query_language=package["query_language"],
            model_context=dict(manifest["model_context"]),
            runner=dict(manifest["runner"]),
        )

    @property
    def database(self) -> dict[str, Any]:
        return self.model_context["database"]

    @property
    def name(self) -> str:
        return str(self.database["name"])

    @property
    def description(self) -> str:
        return str(self.database["description"])

    @property
    def engine(self) -> dict[str, Any]:
        return self.database["engine"]

    @property
    def tsdb(self) -> str:
        version = self.engine.get("version")
        return str(self.engine["name"]) + (f" {version}" if version else "")

    @property
    def schema(self) -> dict[str, Any]:
        return self.model_context["schema"]

    @property
    def time(self) -> dict[str, Any]:
        return self.database["time"]

    @property
    def current_time(self) -> str | None:
        value = self.time.get("current_time")
        return str(value) if value is not None else None

    @property
    def timezone(self) -> str:
        value = self.time.get("timezone")
        return str(value) if value else "UTC"


@dataclass(frozen=True)
class QAItem:
    id: str
    database_id: str
    difficulty: str
    question: str
    gold_query: str
    match_policy: dict[str, Any]
    intents: list[str] = field(default_factory=list)
    intent_count: int = 0
    author: str = ""

    @classmethod
    def from_dict(cls, row: dict[str, Any], database_id: str | None = None) -> "QAItem":
        if "match_policy" not in row:
            qa_id = row.get("id", "<unknown>")
            raise ValueError(f"QA {qa_id} must define match_policy explicitly")
        qa_id = row.get("id", "<unknown>")
        from .results import MatchPolicy

        try:
            MatchPolicy.from_dict(row["match_policy"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"QA {qa_id} has an invalid match_policy: {exc}") from exc
        intents = row.get("intents")
        allowed_intents = {f"C{index}" for index in range(1, 10)}
        if not isinstance(intents, list) or not intents:
            raise ValueError(f"QA {qa_id} must define a non-empty intents array")
        if any(not isinstance(intent, str) or intent not in allowed_intents for intent in intents):
            raise ValueError(f"QA {qa_id} intents must only contain C1-C9")
        canonical_intents = sorted(set(intents), key=lambda value: int(value[1:]))
        if intents != canonical_intents:
            raise ValueError(f"QA {qa_id} intents must be unique and sorted from C1 to C9")
        intent_count = row.get("intent_count")
        if type(intent_count) is not int or intent_count != len(intents):
            raise ValueError(f"QA {qa_id} intent_count must equal the number of unique intents")
        author = row.get("author")
        if author not in {"human", "hybrid"}:
            raise ValueError(f"QA {qa_id} author must be 'human' or 'hybrid'")
        return cls(
            id=row["id"],
            database_id=row.get("database_id") or database_id or "",
            difficulty=row.get("difficulty", ""),
            question=row["question"],
            gold_query=row["gold_query"],
            match_policy=dict(row["match_policy"]),
            intents=list(intents),
            intent_count=intent_count,
            author=author,
        )


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_benchmark(path: str | Path = "benchmark/registry.json") -> tuple[dict[str, DatabaseConfig], list[QAItem]]:
    registry_path = repo_path(path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_dir = registry_path.parent
    databases: dict[str, DatabaseConfig] = {}
    qa_items: list[QAItem] = []

    for package_ref in registry["packages"]:
        package_path = (registry_dir / package_ref).resolve()
        manifest = load_manifest(package_path / "manifest.json")
        database = DatabaseConfig.from_manifest(manifest, package_path)
        if database.id in databases:
            raise ValueError(f"Duplicate database id in package registry: {database.id}")
        databases[database.id] = database

        qa_path = package_path / manifest["package"]["files"]["qa"]
        qa_raw = json.loads(qa_path.read_text(encoding="utf-8"))
        for row in qa_raw["qa"]:
            item = QAItem.from_dict(row, database_id=database.id)
            if item.database_id != database.id:
                raise ValueError(f"QA {item.id} belongs to {item.database_id}, not package {database.id}")
            qa_items.append(item)

    return databases, qa_items


def parse_database_filter(value: str | None, databases: dict[str, DatabaseConfig]) -> set[str]:
    if not value or value.lower() == "all":
        return set(databases)
    selected = {item.strip() for item in value.split(",") if item.strip()}
    unknown = selected.difference(databases)
    if unknown:
        raise ValueError(f"Unknown database id(s): {', '.join(sorted(unknown))}")
    return selected
