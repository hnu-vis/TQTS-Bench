from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jsonschema import Draft202012Validator, FormatChecker


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = ROOT / "benchmark" / "manifest.schema.json"
SCHEMA_MODELS = {
    "relational_table",
    "tagged_timeseries_table",
    "measurement",
    "metric_label",
    "device_tree",
    "datasource",
    "property_graph",
}

PROFILE_ENGINE_PREFIXES: dict[str, set[str]] = {
    "relational_table": {"arc", "bangdb", "cratedb", "dolphindb", "griddb", "ibm_db2", "openmldb", "postgresql", "questdb", "riak_ts", "timescaledb"},
    "tagged_timeseries_table": {"cnosdb", "greptimedb", "machbase_neo", "tdengine"},
    "measurement": {"influxdb_2", "influxdb_3", "opengemini"},
    "metric_label": {"prometheus", "victoriametrics", "m3db"},
    "device_tree": {"apache_iotdb"},
    "datasource": {"apache_druid"},
    "property_graph": {"arcadedb"},
}


class ManifestValidationError(ValueError):
    """A package manifest violates the external schema or semantic constraints."""


@lru_cache(maxsize=4)
def _validator(schema_path: Path = DEFAULT_SCHEMA_PATH) -> Draft202012Validator:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def load_manifest(path: str | Path, *, validate: bool = True) -> dict[str, Any]:
    manifest_path = Path(path).resolve()
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"Cannot read manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestValidationError(f"Manifest root must be an object: {manifest_path}")
    if validate:
        validate_manifest(raw, path=manifest_path)
    return raw


def validate_manifest(manifest: dict[str, Any], *, path: Path | None = None) -> None:
    errors = sorted(_validator().iter_errors(manifest), key=lambda error: list(error.absolute_path))
    if errors:
        formatted = []
        for error in errors[:20]:
            location = "/".join(str(item) for item in error.absolute_path) or "<root>"
            formatted.append(f"{location}: {error.message}")
        if len(errors) > 20:
            formatted.append(f"... {len(errors) - 20} more JSON Schema errors")
        raise ManifestValidationError(_prefix(path) + "\n".join(formatted))

    failures = list(_semantic_failures(manifest, path))
    if failures:
        raise ManifestValidationError(_prefix(path) + "\n".join(failures))


def _prefix(path: Path | None) -> str:
    return f"Invalid manifest {path}:\n" if path else "Invalid manifest:\n"


def _semantic_failures(manifest: dict[str, Any], path: Path | None) -> Iterable[str]:
    package = manifest["package"]
    model_context = manifest["model_context"]
    database = model_context["database"]
    schema = model_context["schema"]
    runner = manifest["runner"]

    if path is not None and path.name == "manifest.json" and path.parent.name != package["id"]:
        yield f"package/id must equal package directory name {path.parent.name!r}"

    package_language = package["query_language"]
    database_language = database["query_language"]
    if not re.match(rf"^{re.escape(package_language)}\s*[:：]", database_language):
        yield "model_context/database/query_language must begin with package/query_language followed by ':'"

    schema_model = package["schema_model"]
    engine_name = database["engine"]["name"]
    if engine_name not in PROFILE_ENGINE_PREFIXES[schema_model]:
        yield f"engine {engine_name!r} is not assigned to schema profile {schema_model!r}"

    if path is not None:
        for file_kind, relative in package["files"].items():
            target = (path.parent / relative).resolve()
            if target.parent != path.parent.resolve():
                yield f"package/files/{file_kind} must stay inside the package directory"
            elif not target.is_file():
                yield f"package/files/{file_kind} does not exist: {relative}"

    previous_end: datetime | None = None
    for index, time_range in enumerate(database["time"]["ranges"]):
        start = _datetime(time_range["start"])
        end = _datetime(time_range["end"])
        if start > end:
            yield f"model_context/database/time/ranges/{index} starts after it ends"
        if previous_end is not None and start <= previous_end:
            yield f"model_context/database/time/ranges/{index} overlaps or is not sorted"
        previous_end = end

    timezone = database["time"]["timezone"]
    if timezone is not None:
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError:
            yield f"model_context/database/time/timezone is not an IANA timezone: {timezone!r}"

    yield from _description_failures(model_context)
    yield from _sensitive_failures(manifest)
    yield from _value_failures(model_context)
    yield from _reference_failures(schema_model, schema)
    yield from _runner_scope_failures(schema_model, schema, runner)


def _datetime(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    # Python 3.10 rejects otherwise valid RFC 3339 timestamps whose fractional
    # seconds exceed microsecond precision.  The validator only orders ranges,
    # so truncate (never round) the extra digits before parsing.  This keeps
    # manifest loading identical in the Python 3.10 method environments and the
    # main Python 3.11+ benchmark environment.
    normalized = re.sub(r"(\.\d{6})\d+(?=[+-]\d{2}:\d{2}$)", r"\1", normalized)
    return datetime.fromisoformat(normalized)


def _sensitive_failures(manifest: dict[str, Any]) -> Iterable[str]:
    forbidden_keys = {"password", "token", "api_key", "secret_value", "credentials"}
    for location, key, value in _walk_mapping(manifest):
        lowered = key.casefold()
        is_secret_reference_name = location == "/runner/config/secrets" and isinstance(value, dict)
        if lowered in forbidden_keys and not is_secret_reference_name:
            yield f"sensitive value key is forbidden at {location}/{key}; use an environment or file reference"
        if isinstance(value, str) and re.search(r"(?i)(bearer\s+[a-z0-9._-]{16,}|sk-[a-z0-9_-]{16,})", value):
            yield f"probable credential literal at {location}/{key}"


def _walk_mapping(node: Any, location: str = "") -> Iterable[tuple[str, str, Any]]:
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{location}/{key}"
            yield location or "<root>", str(key), value
            yield from _walk_mapping(value, child)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk_mapping(value, f"{location}/{index}")


def _value_failures(node: Any, location: str = "model_context") -> Iterable[str]:
    if isinstance(node, dict):
        values = node.get("values")
        if isinstance(values, dict) and values.get("kind") == "enum":
            items = values["items"]
            canonical = [json.dumps(item["value"], ensure_ascii=False, sort_keys=True) for item in items]
            if len(canonical) != len(set(canonical)):
                yield f"{location}/values/items contains duplicate native values"
        elif isinstance(values, dict) and values.get("kind") == "pattern":
            try:
                re.compile(values["pattern"])
            except re.error as exc:
                yield f"{location}/values/pattern is not a valid regular expression: {exc}"
        source_range = node.get("source_range")
        if isinstance(source_range, dict):
            minimum = source_range["minimum"]
            maximum = source_range["maximum"]
            numeric_minimum = isinstance(minimum, (int, float)) and not isinstance(minimum, bool)
            numeric_maximum = isinstance(maximum, (int, float)) and not isinstance(maximum, bool)
            if numeric_minimum and numeric_maximum and minimum > maximum:
                yield f"{location}/source_range minimum exceeds maximum"
            elif numeric_minimum != numeric_maximum or (not numeric_minimum and type(minimum) is not type(maximum)):
                yield f"{location}/source_range endpoints must preserve the same native JSON type"
        if "role" in node and re.search(r"(?:^|\b)(?:bool|boolean)(?:\b|$)", str(node.get("type", "")), re.I):
            enum_items = values.get("items", []) if isinstance(values, dict) and values.get("kind") == "enum" else []
            if not enum_items or not all(type(item.get("value")) is bool for item in enum_items):
                yield f"{location} is Boolean and must declare a complete enum containing only native Boolean values"
        for key, value in node.items():
            yield from _value_failures(value, f"{location}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _value_failures(value, f"{location}/{index}")


def _names(items: list[dict[str, Any]]) -> list[str]:
    return [str(item["name"]) for item in items]


def _duplicate_failures(names: list[str], location: str) -> Iterable[str]:
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        yield f"{location} contains duplicate physical names: {duplicates}"


def _field_map(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fields: dict[str, dict[str, Any]] = {}

    def add(item: dict[str, Any], prefix: str | None = None) -> None:
        name = str(item["name"])
        physical_name = f"{prefix}['{name}']" if prefix else name
        fields[physical_name] = item
        for child in item.get("children", []):
            add(child, physical_name)

    for item in items:
        add(item)
    return fields


def _field_names(items: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []

    def add(item: dict[str, Any], prefix: str | None = None) -> None:
        name = str(item["name"])
        physical_name = f"{prefix}['{name}']" if prefix else name
        names.append(physical_name)
        for child in item.get("children", []):
            add(child, physical_name)

    for item in items:
        add(item)
    return names


def _description_failures(node: Any, location: str = "model_context") -> Iterable[str]:
    if isinstance(node, dict):
        name = node.get("name")
        description = node.get("description")
        if isinstance(description, str) and not description.strip():
            yield f"{location}/description must contain non-whitespace source-grounded text"
        if isinstance(name, str):
            if re.fullmatch(r"physical_(?:object|field)_\d+", name):
                yield f"{location}/name contains a migration placeholder instead of a physical identifier"
            if isinstance(description, str) and description.strip().casefold() == name.strip().casefold():
                yield f"{location}/description merely repeats the physical name"
        for key, value in node.items():
            yield from _description_failures(value, f"{location}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _description_failures(value, f"{location}/{index}")


def _field_role_failures(items: list[dict[str, Any]], allowed: set[str], location: str) -> Iterable[str]:
    for item in items:
        if item["role"] not in allowed:
            yield f"{location}/{item['name']} has role {item['role']!r}; expected one of {sorted(allowed)}"
        yield from _field_role_failures(item.get("children", []), allowed, f"{location}/{item['name']}/children")


def _relationship_failures(
    relationships: list[dict[str, Any]],
    objects: dict[str, dict[str, dict[str, Any]]],
) -> Iterable[str]:
    for relation in relationships:
        if len(relation["from"]["fields"]) != len(relation["to"]["fields"]):
            yield f"relationship {relation['name']} must have the same number of from/to fields"
        for end_name in ("from", "to"):
            end = relation[end_name]
            if end["object"] not in objects:
                yield f"relationship {relation['name']} references unknown object {end['object']!r}"
            else:
                for field in end["fields"]:
                    if field not in objects[end["object"]]:
                        yield f"relationship {relation['name']} references unknown field {field!r}"
    yield from _duplicate_failures(_names(relationships), "schema/relationships")


def _runner_scope_failures(profile: str, schema: dict[str, Any], runner: dict[str, Any]) -> Iterable[str]:
    runner_type = runner["type"]
    config = runner["config"]
    table_scoped = {
        "arc_http_sql", "bangdb_http_sql", "cnosdb_http_sql", "cratedb_http_sql",
        "dolphindb_rest", "greptimedb_http_sql", "griddb_jdbc_sql", "machbase_http_sql",
        "riak_shell_sql", "tdengine_http_sql",
    }
    if runner_type in table_scoped:
        physical = {str(item["name"]) for item in schema["tables"]}
        configured = {str(item) for item in config["tables"]}
        permitted_system_tables = {"information_schema.columns"} if runner_type == "cratedb_http_sql" else set()
        if configured != physical and configured != physical | permitted_system_tables:
            yield f"runner/config/tables must exactly match schema physical tables; configured={sorted(configured)}, schema={sorted(physical)}"
    elif runner_type == "opengemini_http_influxql":
        physical = {str(item["name"]) for item in schema["measurements"]}
        if set(config["measurements"]) != physical:
            yield "runner/config/measurements must exactly match schema measurements"
    elif runner_type == "druid_http_sql":
        physical = {str(item["name"]) for item in schema["datasources"]}
        if {str(config["datasource"])} != physical:
            yield "runner/config/datasource must exactly match the schema datasource"
    elif runner_type == "arcadedb_http_sql":
        physical = {str(item["name"]) for item in [*schema["vertex_types"], *schema["edge_types"]]}
        if set(config["types"]) != physical:
            yield "runner/config/types must exactly match schema vertex and edge types"
    elif runner_type == "iotdb_cli" and config["root_path"] != schema["root_path"]["name"]:
        yield "runner/config/root_path must exactly match schema/root_path/name"
    elif runner_type == "influxdb2_flux":
        buckets = {str(item["name"]) for item in schema["containers"] if item["kind"] == "bucket"}
        if config["bucket"] not in buckets:
            yield "runner/config/bucket must reference a declared bucket container"
    elif runner_type == "influxdb3_http_sql":
        databases = {str(item["name"]) for item in schema["containers"] if item["kind"] == "database"}
        if config["database"] not in databases:
            yield "runner/config/database must reference a declared database container"


def _reference_failures(profile: str, schema: dict[str, Any]) -> Iterable[str]:
    if profile == "relational_table":
        tables = schema["tables"]
        yield from _duplicate_failures(_names(tables), "schema/tables")
        objects = {table["name"]: _field_map(table["columns"]) for table in tables}
        for table in tables:
            fields = objects[table["name"]]
            yield from _duplicate_failures(_field_names(table["columns"]), f"schema/tables/{table['name']}/columns")
            yield from _field_role_failures(
                table["columns"],
                {"primary_key", "foreign_key", "time", "dimension", "measure", "metadata", "technical"},
                f"schema/tables/{table['name']}/columns",
            )
            for key in table.get("keys", []):
                for column in key["columns"]:
                    if column not in fields:
                        yield f"key in {table['name']} references unknown column {column!r}"
            time_column = table.get("time_index", {}).get("column")
            if time_column not in (None, *fields):
                yield f"time_index in {table['name']} references an unknown column"
            elif time_column is not None and fields[time_column]["role"] != "time":
                yield f"time_index column {table['name']}.{time_column} must have role 'time'"
        yield from _relationship_failures(schema.get("relationships", []), objects)
        return

    if profile == "tagged_timeseries_table":
        tables = schema["tables"]
        yield from _duplicate_failures(_names(tables), "schema/tables")
        for table in tables:
            tags = _names(table["tags"])
            visible_fields = [table["time"]["name"], *tags, *_names(table["fields"])]
            yield from _duplicate_failures(visible_fields, f"schema/tables/{table['name']}/physical_fields")
            if table["time"]["role"] != "time":
                yield f"schema/tables/{table['name']}/time must have role 'time'"
            yield from _field_role_failures(table["tags"], {"tag"}, f"schema/tables/{table['name']}/tags")
            yield from _field_role_failures(table["fields"], {"field"}, f"schema/tables/{table['name']}/fields")
            if set(table["series_identity"]["tags"]) != set(tags):
                yield f"series_identity for {table['name']} must reference every and only declared tag"
        return

    if profile == "measurement":
        containers = [str(container["id"]) for container in schema["containers"]]
        yield from _duplicate_failures(containers, "schema/containers")
        yield from _duplicate_failures(_names(schema["measurements"]), "schema/measurements")
        objects: dict[str, dict[str, dict[str, Any]]] = {}
        for measurement in schema["measurements"]:
            if measurement["container"] not in containers:
                yield f"measurement {measurement['name']} references unknown container {measurement['container']!r}"
            tags = _names(measurement["tags"])
            visible_fields = [measurement["time"]["name"], *tags, *_names(measurement["fields"])]
            objects[measurement["name"]] = {
                field["name"]: field
                for field in [measurement["time"], *measurement["tags"], *measurement["fields"]]
            }
            yield from _duplicate_failures(visible_fields, f"schema/measurements/{measurement['name']}/physical_fields")
            if measurement["time"]["role"] != "time":
                yield f"schema/measurements/{measurement['name']}/time must have role 'time'"
            yield from _field_role_failures(measurement["tags"], {"tag"}, f"schema/measurements/{measurement['name']}/tags")
            yield from _field_role_failures(measurement["fields"], {"field"}, f"schema/measurements/{measurement['name']}/fields")
            if set(measurement["series_identity"]["tags"]) != set(tags):
                yield f"series_identity for {measurement['name']} must reference every and only declared tag"
        yield from _relationship_failures(schema.get("relationships", []), objects)
        return

    if profile == "metric_label":
        shared = _names(schema.get("shared_labels", []))
        metric_names = _names(schema["metrics"])
        yield from _duplicate_failures(shared, "schema/shared_labels")
        yield from _field_role_failures(schema.get("shared_labels", []), {"label"}, "schema/shared_labels")
        yield from _duplicate_failures(metric_names, "schema/metrics")
        for metric in schema["metrics"]:
            unknown = set(metric.get("shared_label_refs", [])) - set(shared)
            if unknown:
                yield f"metric {metric['name']} references unknown shared labels: {sorted(unknown)}"
            visible_labels = [*metric.get("shared_label_refs", []), *_names(metric["labels"])]
            yield from _duplicate_failures(visible_labels, f"schema/metrics/{metric['name']}/labels")
            yield from _field_role_failures(metric["labels"], {"label"}, f"schema/metrics/{metric['name']}/labels")
        families = schema.get("metric_families", [])
        yield from _duplicate_failures(_names(families), "schema/metric_families")
        for family in families:
            missing = sorted(set(family["components"].values()) - set(metric_names))
            if missing:
                yield f"metric family {family['name']} references unknown component metrics: {missing}"
        return

    if profile == "device_tree":
        yield from _duplicate_failures(_names(schema["device_templates"]), "schema/device_templates")
        for template in schema["device_templates"]:
            parameters = _names(template["path_parameters"])
            placeholders = re.findall(r"<([^>]+)>", template["path_pattern"])
            if placeholders != parameters:
                yield f"path parameters for {template['name']} must match path_pattern placeholders in order"
            visible_fields = [*parameters, template["time"]["name"], *_names(template["measurements"])]
            yield from _duplicate_failures(visible_fields, f"schema/device_templates/{template['name']}/physical_fields")
            yield from _field_role_failures(template["path_parameters"], {"path_parameter"}, f"schema/device_templates/{template['name']}/path_parameters")
            if template["time"]["role"] != "time":
                yield f"schema/device_templates/{template['name']}/time must have role 'time'"
            yield from _field_role_failures(template["measurements"], {"measurement"}, f"schema/device_templates/{template['name']}/measurements")
        return

    if profile == "datasource":
        yield from _duplicate_failures(_names(schema["datasources"]), "schema/datasources")
        for datasource in schema["datasources"]:
            visible_fields = [
                datasource["time"]["name"],
                *_names(datasource["dimensions"]),
                *_names(datasource["metrics"]),
            ]
            yield from _duplicate_failures(visible_fields, f"schema/datasources/{datasource['name']}/physical_fields")
            if datasource["time"]["role"] != "time":
                yield f"schema/datasources/{datasource['name']}/time must have role 'time'"
            yield from _field_role_failures(datasource["dimensions"], {"dimension"}, f"schema/datasources/{datasource['name']}/dimensions")
            yield from _field_role_failures(datasource["metrics"], {"metric"}, f"schema/datasources/{datasource['name']}/metrics")
            for metric in datasource["metrics"]:
                if not metric.get("aggregation"):
                    yield f"Druid metric {datasource['name']}.{metric['name']} must declare its natural aggregation"
        return

    if profile == "property_graph":
        vertices = _names(schema["vertex_types"])
        edges = _names(schema["edge_types"])
        yield from _duplicate_failures(vertices, "schema/vertex_types")
        yield from _duplicate_failures(edges, "schema/edge_types")
        for vertex in schema["vertex_types"]:
            properties = _field_map(vertex["properties"])
            yield from _duplicate_failures(_field_names(vertex["properties"]), f"schema/vertex_types/{vertex['name']}/properties")
            yield from _field_role_failures(
                vertex["properties"],
                {"primary_key", "foreign_key", "time", "dimension", "measure", "metadata", "technical"},
                f"schema/vertex_types/{vertex['name']}/properties",
            )
            for key in vertex.get("keys", []):
                for prop in key["properties"]:
                    if prop not in properties:
                        yield f"key in vertex {vertex['name']} references unknown property {prop!r}"
        for edge in schema["edge_types"]:
            if edge["from"] not in vertices or edge["to"] not in vertices:
                yield f"edge {edge['name']} has an unknown endpoint"
            properties = _field_map(edge["properties"])
            yield from _duplicate_failures(_field_names(edge["properties"]), f"schema/edge_types/{edge['name']}/properties")
            yield from _field_role_failures(
                edge["properties"],
                {"primary_key", "foreign_key", "time", "dimension", "measure", "metadata", "technical"},
                f"schema/edge_types/{edge['name']}/properties",
            )


def validate_registry(registry_path: str | Path = ROOT / "benchmark" / "registry.json") -> list[Path]:
    registry_path = Path(registry_path).resolve()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    manifests = []
    seen: set[str] = set()
    for package_ref in registry["packages"]:
        manifest_path = (registry_path.parent / package_ref / "manifest.json").resolve()
        manifest = load_manifest(manifest_path)
        package_id = manifest["package"]["id"]
        if package_id in seen:
            raise ManifestValidationError(f"Duplicate package id in registry: {package_id}")
        seen.add(package_id)
        manifests.append(manifest_path)
    return manifests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate static TS_T2Sbench package manifests.")
    parser.add_argument("paths", nargs="*", type=Path, help="Manifest paths; validates the registry when omitted.")
    args = parser.parse_args(argv)
    paths = args.paths or validate_registry()
    if args.paths:
        for path in paths:
            load_manifest(path)
    print(f"validated {len(paths)} static manifest(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
