from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Literal, Sequence

from .config import DatabaseConfig


SchemaMode = Literal["none", "lexical", "full"]

DEFAULT_FULL_SCHEMA_MAX_BYTES = 500_000
DEFAULT_HEADER_TOP_K = 15
DEFAULT_FIELD_TOP_K = 40
DEFAULT_VALUE_TOP_K = 40

_IDENTIFIER = re.compile(r"[A-Za-z0-9]+(?:[_:./-][A-Za-z0-9]+)+")
_ASCII_WORD = re.compile(r"[A-Za-z0-9]+")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@dataclass(frozen=True)
class SchemaSelectionConfig:
    """Controls prompt-time schema input.

    When ``mode`` is omitted, schemas no larger than
    ``full_schema_max_bytes`` are passed through unchanged and larger schemas
    use deterministic BM25 lexical selection. Explicit ``none``, ``lexical``,
    and ``full`` modes retain the historical command-line overrides.
    """

    mode: SchemaMode | None = None
    full_schema_max_bytes: int = DEFAULT_FULL_SCHEMA_MAX_BYTES
    header_top_k: int = DEFAULT_HEADER_TOP_K
    field_top_k: int = DEFAULT_FIELD_TOP_K
    value_top_k: int = DEFAULT_VALUE_TOP_K

    def __post_init__(self) -> None:
        if self.mode not in {None, "none", "lexical", "full"}:
            raise ValueError(f"Unsupported schema mode: {self.mode}")
        if self.full_schema_max_bytes < 0:
            raise ValueError("full_schema_max_bytes must be non-negative")
        if self.header_top_k <= 0:
            raise ValueError("header_top_k must be positive")
        if self.field_top_k <= 0:
            raise ValueError("field_top_k must be positive")
        if self.value_top_k <= 0:
            raise ValueError("value_top_k must be positive")

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.mode or "auto",
            "full_schema_max_bytes": self.full_schema_max_bytes,
            "header_top_k": self.header_top_k,
            "field_top_k": self.field_top_k,
            "value_top_k": self.value_top_k,
        }


@dataclass(frozen=True)
class SchemaSelection:
    schema: dict[str, Any]
    requested_mode: str
    resolved_mode: SchemaMode
    full_schema_bytes: int
    selected_schema_bytes: int
    full_header_count: int
    selected_header_count: int
    full_field_count: int
    selected_field_count: int
    full_value_count: int
    selected_value_count: int
    selected_headers: tuple[str, ...] = ()
    selected_fields: tuple[str, ...] = ()
    partial_value_set_count: int = 0
    zero_score_fallback: bool = False

    def metadata(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "resolved_mode": self.resolved_mode,
            "question_dependent_selection": self.resolved_mode == "lexical",
            "full_schema_bytes": self.full_schema_bytes,
            "selected_schema_bytes": self.selected_schema_bytes,
            "full_header_count": self.full_header_count,
            "selected_header_count": self.selected_header_count,
            "full_field_count": self.full_field_count,
            "selected_field_count": self.selected_field_count,
            "full_value_count": self.full_value_count,
            "selected_value_count": self.selected_value_count,
            "selected_headers": list(self.selected_headers),
            "selected_fields": list(self.selected_fields),
            "partial_value_set_count": self.partial_value_set_count,
            "zero_score_fallback": self.zero_score_fallback,
        }


@dataclass(frozen=True)
class _FieldRecord:
    slot: str
    index: int | None
    name: str
    identifier: str
    node: dict[str, Any]
    mandatory: bool = False

    @property
    def key(self) -> tuple[str, int | None]:
        return self.slot, self.index


@dataclass(frozen=True)
class _ObjectRecord:
    position: int
    section: str
    index: int
    name: str
    identifier: str
    node: dict[str, Any]
    fields: tuple[_FieldRecord, ...]
    search_text: str
    field_index: "_BM25Index"


@dataclass
class _BM25Index:
    documents: Sequence[str]
    k1: float = 1.5
    b: float = 0.75
    _tokens: list[list[str]] = field(init=False, repr=False)
    _term_frequencies: list[Counter[str]] = field(init=False, repr=False)
    _idf: dict[str, float] = field(init=False, repr=False)
    _average_length: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._tokens = [tokenize(document) for document in self.documents]
        self._term_frequencies = [Counter(tokens) for tokens in self._tokens]
        document_count = len(self._tokens)
        self._average_length = (
            sum(len(tokens) for tokens in self._tokens) / document_count if document_count else 0.0
        )
        document_frequencies: Counter[str] = Counter()
        for tokens in self._tokens:
            document_frequencies.update(set(tokens))
        self._idf = {
            term: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequencies.items()
        }

    def top_indices(self, query: str, top_k: int) -> list[int]:
        query_terms = set(tokenize(query))
        if not query_terms or not self._tokens:
            return []
        scores: list[tuple[float, int]] = []
        for index, (tokens, frequencies) in enumerate(zip(self._tokens, self._term_frequencies)):
            document_length = len(tokens)
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                length_normalization = 1.0
                if self._average_length:
                    length_normalization = 1.0 - self.b + self.b * document_length / self._average_length
                denominator = frequency + self.k1 * length_normalization
                score += self._idf.get(term, 0.0) * frequency * (self.k1 + 1.0) / denominator
            if score > 0.0:
                scores.append((score, index))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [index for _, index in scores[:top_k]]


@dataclass
class _SchemaIndex:
    profile: str
    schema: dict[str, Any]
    objects: tuple[_ObjectRecord, ...] = field(init=False)
    header_index: _BM25Index = field(init=False)

    def __post_init__(self) -> None:
        raw_objects = _main_objects(self.profile, self.schema)
        records: list[_ObjectRecord] = []
        for position, (section, index, node) in enumerate(raw_objects):
            name = str(node["name"])
            fields = tuple(_field_records(self.profile, section, node, self.schema))
            extra = _object_search_context(self.profile, section, node, self.schema)
            search_text = " ".join((*_search_parts(node), *extra))
            records.append(
                _ObjectRecord(
                    position=position,
                    section=section,
                    index=index,
                    name=name,
                    identifier=f"{section}:{name}",
                    node=node,
                    fields=fields,
                    search_text=search_text,
                    field_index=_BM25Index(
                        [" ".join(_search_parts(record.node)) for record in fields]
                    ),
                )
            )
        self.objects = tuple(records)
        self.header_index = _BM25Index([record.search_text for record in self.objects])


class SchemaSelector:
    """Select full, empty, or BM25-ranked excerpts of all seven schema profiles."""

    def __init__(self, config: SchemaSelectionConfig | None = None):
        self.config = config or SchemaSelectionConfig()
        self._indexes: dict[str, _SchemaIndex] = {}

    def select(self, database: DatabaseConfig, question: str) -> SchemaSelection:
        full_schema = database.schema
        full_bytes = _schema_bytes(full_schema)
        raw_objects = _main_objects(database.schema_model, full_schema)
        full_header_count = len(raw_objects)
        full_field_count = sum(
            len(_field_records(database.schema_model, section, node, full_schema))
            for section, _, node in raw_objects
        )
        full_value_count = _enum_item_count(full_schema)
        requested_mode = self.config.mode or "auto"
        if self.config.mode is None:
            resolved_mode: SchemaMode = (
                "full" if full_bytes <= self.config.full_schema_max_bytes else "lexical"
            )
        else:
            resolved_mode = self.config.mode

        if resolved_mode == "none":
            selected: dict[str, Any] = {}
            return SchemaSelection(
                schema=selected,
                requested_mode=requested_mode,
                resolved_mode=resolved_mode,
                full_schema_bytes=full_bytes,
                selected_schema_bytes=_schema_bytes(selected),
                full_header_count=full_header_count,
                selected_header_count=0,
                full_field_count=full_field_count,
                selected_field_count=0,
                full_value_count=full_value_count,
                selected_value_count=0,
            )

        if resolved_mode == "full":
            return SchemaSelection(
                schema=full_schema,
                requested_mode=requested_mode,
                resolved_mode=resolved_mode,
                full_schema_bytes=full_bytes,
                selected_schema_bytes=full_bytes,
                full_header_count=full_header_count,
                selected_header_count=full_header_count,
                full_field_count=full_field_count,
                selected_field_count=full_field_count,
                full_value_count=full_value_count,
                selected_value_count=full_value_count,
                selected_headers=tuple(
                    f"{section}:{node['name']}" for section, _, node in raw_objects
                ),
            )

        index = self._indexes.get(database.id)
        if index is None or index.schema is not full_schema or index.profile != database.schema_model:
            index = _SchemaIndex(database.schema_model, full_schema)
            self._indexes[database.id] = index

        header_positions = index.header_index.top_indices(question, self.config.header_top_k)
        zero_score_fallback = False
        if not header_positions and index.objects:
            header_positions = [0]
            zero_score_fallback = True
        selected_positions = set(header_positions)
        _expand_object_closure(database.schema_model, full_schema, index.objects, selected_positions)

        selected_field_keys: dict[int, set[tuple[str, int | None]]] = {}
        selected_field_paths: list[str] = []
        for position in sorted(selected_positions):
            record = index.objects[position]
            field_positions = record.field_index.top_indices(question, self.config.field_top_k)
            keys = {record.fields[item].key for item in field_positions}
            keys.update(field.key for field in record.fields if field.mandatory)
            if not keys:
                fallback = next((field for field in record.fields if field.slot != "sample"), None)
                if fallback is not None:
                    keys.add(fallback.key)
            _add_structural_field_closure(database.schema_model, record, keys)
            selected_field_keys[position] = keys

        relationships = _selected_relationships(
            database.schema_model,
            full_schema,
            index.objects,
            selected_positions,
        )
        for relationship in relationships:
            for endpoint in (relationship["from"], relationship["to"]):
                position = _object_position(index.objects, str(endpoint["object"]))
                if position is None or position not in selected_positions:
                    continue
                record = index.objects[position]
                keys = selected_field_keys.setdefault(position, set())
                for name in endpoint["fields"]:
                    _add_named_field(record, keys, str(name))

        for position in sorted(selected_positions):
            record = index.objects[position]
            keys = selected_field_keys.get(position, set())
            selected_field_paths.extend(
                field.identifier for field in record.fields if field.key in keys
            )

        selected_schema, partial_value_sets = _materialize_schema(
            database.schema_model,
            full_schema,
            index.objects,
            selected_positions,
            selected_field_keys,
            relationships,
            question,
            self.config.value_top_k,
        )
        selected_objects = _main_objects(database.schema_model, selected_schema)
        selected_field_count = sum(
            len(_field_records(database.schema_model, section, node, selected_schema))
            for section, _, node in selected_objects
        )
        return SchemaSelection(
            schema=selected_schema,
            requested_mode=requested_mode,
            resolved_mode=resolved_mode,
            full_schema_bytes=full_bytes,
            selected_schema_bytes=_schema_bytes(selected_schema),
            full_header_count=full_header_count,
            selected_header_count=len(selected_objects),
            full_field_count=full_field_count,
            selected_field_count=selected_field_count,
            full_value_count=full_value_count,
            selected_value_count=_enum_item_count(selected_schema),
            selected_headers=tuple(
                index.objects[position].identifier for position in sorted(selected_positions)
            ),
            selected_fields=tuple(selected_field_paths),
            partial_value_set_count=partial_value_sets,
            zero_score_fallback=zero_score_fallback,
        )


def database_with_selected_schema(
    database: DatabaseConfig,
    selection: SchemaSelection,
) -> DatabaseConfig:
    """Return a prompt-only database view without mutating the static manifest data."""

    return replace(
        database,
        model_context={
            "database": database.model_context["database"],
            "schema": selection.schema,
            **({"prompt": copy.deepcopy(database.model_context["prompt"])}
               if "prompt" in database.model_context else {}),
        },
    )


def tokenize(text: str) -> list[str]:
    """Tokenize identifiers, English text, numbers, and CJK without dependencies."""

    text = str(text)
    tokens: list[str] = []
    tokens.extend(identifier.casefold() for identifier in _IDENTIFIER.findall(text))
    expanded = _CAMEL_BOUNDARY.sub(" ", text)
    tokens.extend(word.casefold() for word in _ASCII_WORD.findall(expanded))
    for run in _CJK_RUN.findall(text):
        tokens.append(run)
        tokens.extend(run)
        tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _schema_bytes(schema: dict[str, Any]) -> int:
    return len(
        json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def _main_objects(
    profile: str,
    schema: dict[str, Any],
) -> list[tuple[str, int, dict[str, Any]]]:
    sections: tuple[str, ...]
    if profile in {"relational_table", "tagged_timeseries_table"}:
        sections = ("tables",)
    elif profile == "measurement":
        sections = ("measurements",)
    elif profile == "metric_label":
        sections = ("metrics",)
    elif profile == "device_tree":
        sections = ("device_templates",)
    elif profile == "datasource":
        sections = ("datasources",)
    elif profile == "property_graph":
        sections = ("vertex_types", "edge_types")
    else:
        raise ValueError(f"Unsupported schema profile: {profile}")
    return [
        (section, index, node)
        for section in sections
        for index, node in enumerate(schema.get(section, []))
    ]


def _field_records(
    profile: str,
    section: str,
    node: dict[str, Any],
    schema: dict[str, Any],
) -> list[_FieldRecord]:
    object_name = str(node["name"])
    records: list[_FieldRecord] = []

    def add_array(slot: str, *, mandatory: bool = False) -> None:
        for index, field_node in enumerate(node.get(slot, [])):
            name = str(field_node["name"])
            records.append(
                _FieldRecord(
                    slot,
                    index,
                    name,
                    f"{section}:{object_name}.{slot}:{name}",
                    field_node,
                    mandatory,
                )
            )

    def add_single(slot: str, *, mandatory: bool = True) -> None:
        field_node = node.get(slot)
        if isinstance(field_node, dict):
            name = str(field_node["name"])
            records.append(
                _FieldRecord(
                    slot,
                    None,
                    name,
                    f"{section}:{object_name}.{slot}:{name}",
                    field_node,
                    mandatory,
                )
            )

    if profile == "relational_table":
        add_array("columns")
        records = [replace(record, mandatory=record.node.get("role") == "time") for record in records]
    elif profile == "tagged_timeseries_table":
        add_single("time")
        add_array("tags")
        add_array("fields")
    elif profile == "measurement":
        add_single("time")
        add_array("tags")
        add_array("fields")
    elif profile == "metric_label":
        sample_node = {
            key: value
            for key, value in node.items()
            if key not in {"labels", "shared_label_refs"}
        }
        records.append(
            _FieldRecord(
                "sample",
                None,
                object_name,
                f"{section}:{object_name}.sample",
                sample_node,
                True,
            )
        )
        add_array("labels")
        shared_by_name = {item["name"]: (index, item) for index, item in enumerate(schema.get("shared_labels", []))}
        for shared_name in node.get("shared_label_refs", []):
            shared_index, shared_node = shared_by_name[shared_name]
            records.append(
                _FieldRecord(
                    "shared_label_refs",
                    shared_index,
                    str(shared_name),
                    f"{section}:{object_name}.shared_label:{shared_name}",
                    shared_node,
                )
            )
    elif profile == "device_tree":
        add_array("path_parameters", mandatory=True)
        add_single("time")
        add_array("measurements")
    elif profile == "datasource":
        add_single("time")
        add_array("dimensions")
        add_array("metrics")
    elif profile == "property_graph":
        add_array("properties")
    return records


def _search_parts(node: Any) -> Iterable[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "completeness":
                continue
            yield str(key)
            yield from _search_parts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _search_parts(value)
    elif node is not None:
        yield str(node)


def _object_search_context(
    profile: str,
    section: str,
    node: dict[str, Any],
    schema: dict[str, Any],
) -> tuple[str, ...]:
    name = str(node["name"])
    parts: list[str] = []
    for relationship in schema.get("relationships", []):
        if name in {relationship["from"]["object"], relationship["to"]["object"]}:
            parts.extend(_search_parts(relationship))
    if profile == "measurement":
        container_id = node["container"]
        for container in schema.get("containers", []):
            if container["id"] == container_id:
                parts.extend(_search_parts(container))
    elif profile == "metric_label":
        for family in schema.get("metric_families", []):
            if name in family["components"].values():
                parts.extend(_search_parts(family))
    elif profile == "device_tree":
        parts.extend(_search_parts(schema.get("root_path", {})))
    elif profile == "property_graph":
        if section == "edge_types":
            endpoints = {node["from"], node["to"]}
            for vertex in schema.get("vertex_types", []):
                if vertex["name"] in endpoints:
                    parts.extend(_search_parts(vertex))
        else:
            for edge in schema.get("edge_types", []):
                if name in {edge["from"], edge["to"]}:
                    parts.extend(_search_parts(edge))
    return tuple(parts)


def _expand_object_closure(
    profile: str,
    schema: dict[str, Any],
    objects: Sequence[_ObjectRecord],
    selected: set[int],
) -> None:
    if profile == "metric_label":
        changed = True
        while changed:
            changed = False
            names = {objects[position].name for position in selected}
            for family in schema.get("metric_families", []):
                components = set(family["components"].values())
                if not names.intersection(components):
                    continue
                for component in components:
                    position = _object_position(objects, component, section="metrics")
                    if position is not None and position not in selected:
                        selected.add(position)
                        changed = True
    elif profile == "property_graph":
        changed = True
        while changed:
            changed = False
            for position in list(selected):
                record = objects[position]
                if record.section != "edge_types":
                    continue
                for endpoint in (record.node["from"], record.node["to"]):
                    endpoint_position = _object_position(objects, str(endpoint), section="vertex_types")
                    if endpoint_position is not None and endpoint_position not in selected:
                        selected.add(endpoint_position)
                        changed = True
            vertex_names = {
                objects[position].name
                for position in selected
                if objects[position].section == "vertex_types"
            }
            for position, record in enumerate(objects):
                if record.section != "edge_types" or position in selected:
                    continue
                if {record.node["from"], record.node["to"]}.issubset(vertex_names):
                    selected.add(position)
                    changed = True


def _object_position(
    objects: Sequence[_ObjectRecord],
    name: str,
    *,
    section: str | None = None,
) -> int | None:
    return next(
        (
            record.position
            for record in objects
            if record.name == name and (section is None or record.section == section)
        ),
        None,
    )


def _add_structural_field_closure(
    profile: str,
    record: _ObjectRecord,
    keys: set[tuple[str, int | None]],
) -> None:
    names: set[str] = set()
    if profile == "relational_table":
        for key in record.node.get("keys", []):
            names.update(str(name) for name in key["columns"])
        if "time_index" in record.node:
            names.add(str(record.node["time_index"]["column"]))
        if "partitioning" in record.node:
            names.update(str(name) for name in record.node["partitioning"]["columns"])
    elif profile == "tagged_timeseries_table":
        names.update(str(name) for name in record.node["series_identity"]["tags"])
        for key in record.node.get("keys", []):
            names.update(str(name) for name in key["columns"])
    elif profile == "measurement":
        names.update(str(name) for name in record.node["series_identity"]["tags"])
    elif profile == "property_graph" and record.section == "vertex_types":
        for key in record.node.get("keys", []):
            names.update(str(name) for name in key["properties"])
    for name in names:
        _add_named_field(record, keys, name)

    required_slot = {
        "tagged_timeseries_table": "fields",
        "measurement": "fields",
        "device_tree": "measurements",
    }.get(profile)
    if required_slot and not any(slot == required_slot for slot, _ in keys):
        fallback = next(
            (field_record for field_record in record.fields if field_record.slot == required_slot),
            None,
        )
        if fallback is not None:
            keys.add(fallback.key)


def _add_named_field(
    record: _ObjectRecord,
    keys: set[tuple[str, int | None]],
    name: str,
) -> None:
    for field_record in record.fields:
        if field_record.name == name:
            keys.add(field_record.key)
            return


def _selected_relationships(
    profile: str,
    schema: dict[str, Any],
    objects: Sequence[_ObjectRecord],
    selected: set[int],
) -> list[dict[str, Any]]:
    if profile not in {"relational_table", "measurement"}:
        return []
    names = {objects[position].name for position in selected}
    return [
        relationship
        for relationship in schema.get("relationships", [])
        if relationship["from"]["object"] in names and relationship["to"]["object"] in names
    ]


def _materialize_schema(
    profile: str,
    schema: dict[str, Any],
    objects: Sequence[_ObjectRecord],
    selected_positions: set[int],
    selected_field_keys: dict[int, set[tuple[str, int | None]]],
    relationships: list[dict[str, Any]],
    question: str,
    value_top_k: int,
) -> tuple[dict[str, Any], int]:
    selected_objects: list[tuple[_ObjectRecord, dict[str, Any]]] = []
    partial_value_sets = 0
    for position in sorted(selected_positions):
        record = objects[position]
        materialized = _materialize_object(
            profile,
            record,
            selected_field_keys.get(position, set()),
        )
        partial_value_sets += _prune_enum_values(materialized, question, value_top_k)
        selected_objects.append((record, materialized))

    if profile == "relational_table":
        result: dict[str, Any] = {
            "tables": [node for record, node in selected_objects if record.section == "tables"]
        }
        if relationships:
            result["relationships"] = copy.deepcopy(relationships)
        return result, partial_value_sets
    if profile == "tagged_timeseries_table":
        return {"tables": [node for _, node in selected_objects]}, partial_value_sets
    if profile == "measurement":
        container_ids = {node["container"] for _, node in selected_objects}
        result = {
            "containers": [
                copy.deepcopy(container)
                for container in schema["containers"]
                if container["id"] in container_ids
            ],
            "measurements": [node for _, node in selected_objects],
        }
        if relationships:
            result["relationships"] = copy.deepcopy(relationships)
        return result, partial_value_sets
    if profile == "metric_label":
        selected_refs = {
            name
            for _, node in selected_objects
            for name in node.get("shared_label_refs", [])
        }
        shared_labels = [
            copy.deepcopy(label)
            for label in schema.get("shared_labels", [])
            if label["name"] in selected_refs
        ]
        shared_wrapper = {"shared_labels": shared_labels}
        partial_value_sets += _prune_enum_values(shared_wrapper, question, value_top_k)
        selected_metric_names = {node["name"] for _, node in selected_objects}
        families = [
            copy.deepcopy(family)
            for family in schema.get("metric_families", [])
            if selected_metric_names.intersection(family["components"].values())
        ]
        result = {"metrics": [node for _, node in selected_objects]}
        if shared_wrapper["shared_labels"]:
            result["shared_labels"] = shared_wrapper["shared_labels"]
        if families:
            result["metric_families"] = families
        return result, partial_value_sets
    if profile == "device_tree":
        return {
            "root_path": copy.deepcopy(schema["root_path"]),
            "device_templates": [node for _, node in selected_objects],
        }, partial_value_sets
    if profile == "datasource":
        return {"datasources": [node for _, node in selected_objects]}, partial_value_sets
    if profile == "property_graph":
        return {
            "vertex_types": [node for record, node in selected_objects if record.section == "vertex_types"],
            "edge_types": [node for record, node in selected_objects if record.section == "edge_types"],
        }, partial_value_sets
    raise ValueError(f"Unsupported schema profile: {profile}")


def _materialize_object(
    profile: str,
    record: _ObjectRecord,
    selected_keys: set[tuple[str, int | None]],
) -> dict[str, Any]:
    result = copy.deepcopy(record.node)

    def filter_array(slot: str) -> None:
        result[slot] = [
            copy.deepcopy(field_record.node)
            for field_record in record.fields
            if field_record.slot == slot and field_record.key in selected_keys
        ]

    if profile == "relational_table":
        filter_array("columns")
    elif profile in {"tagged_timeseries_table", "measurement"}:
        filter_array("tags")
        filter_array("fields")
    elif profile == "metric_label":
        filter_array("labels")
        result["shared_label_refs"] = [
            field_record.name
            for field_record in record.fields
            if field_record.slot == "shared_label_refs" and field_record.key in selected_keys
        ]
    elif profile == "device_tree":
        filter_array("path_parameters")
        filter_array("measurements")
    elif profile == "datasource":
        filter_array("dimensions")
        filter_array("metrics")
    elif profile == "property_graph":
        filter_array("properties")
    return result


@dataclass(frozen=True)
class _ValueRecord:
    values_path: tuple[str | int, ...]
    item_index: int
    item: dict[str, Any]
    search_text: str


def _prune_enum_values(node: dict[str, Any], question: str, top_k: int) -> int:
    records = list(_value_records(node))
    if len(records) <= top_k:
        return 0
    selected_positions = _BM25Index([record.search_text for record in records]).top_indices(
        question,
        top_k,
    )
    selected = {position for position in selected_positions}
    grouped: dict[tuple[str | int, ...], list[dict[str, Any]]] = {}
    original_counts: Counter[tuple[str | int, ...]] = Counter()
    for position, record in enumerate(records):
        original_counts[record.values_path] += 1
        if position in selected:
            grouped.setdefault(record.values_path, []).append(copy.deepcopy(record.item))

    partial_sets = 0
    for path, original_count in sorted(original_counts.items(), key=lambda item: repr(item[0]), reverse=True):
        parent = _path_get(node, path[:-1])
        values = parent.get(path[-1])
        items = grouped.get(path, [])
        if not items:
            del parent[path[-1]]
            partial_sets += 1
            continue
        values["items"] = items
        if len(items) < original_count:
            values.pop("completeness", None)
            partial_sets += 1
    return partial_sets


def _value_records(node: Any) -> Iterable[_ValueRecord]:
    yield from _walk_value_records(node, (), "", "")


def _walk_value_records(
    node: Any,
    path: tuple[str | int, ...],
    nearest_name: str,
    nearest_description: str,
) -> Iterable[_ValueRecord]:
    if isinstance(node, dict):
        local_name = str(node.get("name", nearest_name))
        local_description = str(node.get("description", nearest_description))
        values = node.get("values")
        if isinstance(values, dict) and values.get("kind") == "enum":
            values_path = (*path, "values")
            for index, item in enumerate(values.get("items", [])):
                yield _ValueRecord(
                    values_path=values_path,
                    item_index=index,
                    item=item,
                    search_text=" ".join(
                        (
                            local_name,
                            local_description,
                            str(item.get("value")),
                            str(item.get("description", "")),
                        )
                    ),
                )
        for key, value in node.items():
            if key == "values":
                continue
            yield from _walk_value_records(
                value,
                (*path, key),
                local_name,
                local_description,
            )
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk_value_records(
                value,
                (*path, index),
                nearest_name,
                nearest_description,
            )


def _path_get(node: Any, path: tuple[str | int, ...]) -> Any:
    target = node
    for component in path:
        target = target[component]
    return target


def _enum_item_count(node: Any) -> int:
    if isinstance(node, dict):
        count = 0
        values = node.get("values")
        if isinstance(values, dict) and values.get("kind") == "enum":
            count += len(values.get("items", []))
        return count + sum(
            _enum_item_count(value)
            for key, value in node.items()
            if key != "values"
        )
    if isinstance(node, list):
        return sum(_enum_item_count(value) for value in node)
    return 0
