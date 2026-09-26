"""Lossless, profile-independent table reshaping after protocol decoding.

This module deliberately never infers business identities or aggregates duplicate
coordinates. Unknown answer branches survive the transformation.
"""
from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class TabularRule:
    row_keys: tuple
    field_columns: tuple[str, ...]
    value_columns: tuple[tuple[str, str], ...]
    fields: tuple[tuple[tuple[str, ...], str], ...]
    drop_columns: tuple[str, ...] = ()
    missing_fields: str = "preserve"
    unknown_fields: str = "preserve"
    where: tuple = ()

    @classmethod
    def from_raw(cls, raw: Any):
        from .results import (_mapping, _reject_unknown, _normalize_column,
                              _normalize_cell, _string_tuple, ReshapeKey)
        raw = _mapping(raw, "tabular reshape")
        _reject_unknown(raw, {"type", "row_keys", "field_columns", "value_columns",
                              "fields", "drop_columns", "missing_fields", "unknown_fields", "where"}, "tabular reshape")
        keys = raw.get("row_keys", [])
        if not isinstance(keys, list):
            raise ValueError("tabular.row_keys must be a list")
        keys = tuple(ReshapeKey.from_raw(k) for k in keys)
        field_columns = tuple(_normalize_column(c) for c in _string_tuple(raw.get("field_columns", []), "field_columns"))
        if not field_columns or len(set(field_columns)) != len(field_columns):
            raise ValueError("tabular.field_columns requires distinct column names")
        values = _mapping(raw.get("value_columns"), "tabular.value_columns")
        if not values or any(not isinstance(v, str) or v.count("{field}") != 1 for v in values.values()):
            raise ValueError("value_columns maps inputs to output templates containing {field} once")
        values = tuple((_normalize_column(k), _normalize_column(v)) for k, v in values.items())
        fields_raw = raw.get("fields", {})
        if isinstance(fields_raw, dict):
            if len(field_columns) != 1 and fields_raw:
                raise ValueError("composite fields require a list of {key: [...], output: name}")
            fields_raw = [{"key": [k], "output": v} for k, v in fields_raw.items()]
        if not isinstance(fields_raw, list):
            raise ValueError("tabular.fields must be a mapping or list")
        fields = []
        for entry in fields_raw:
            entry = _mapping(entry, "tabular.fields entry")
            _reject_unknown(entry, {"key", "output"}, "tabular.fields entry")
            key = entry.get("key")
            if not isinstance(key, list) or len(key) != len(field_columns) or not isinstance(entry.get("output"), str):
                raise ValueError("field key arity must match field_columns; output must be a string")
            fields.append((tuple(_normalize_cell(v) for v in key), _normalize_column(entry["output"])))
        if len({k for k, _ in fields}) != len(fields):
            raise ValueError("duplicate tabular field key")
        outputs = [k.output for k in keys] + [t.replace("{field}", f) for _, f in fields for _, t in values]
        if len(set(outputs)) != len(outputs):
            raise ValueError("tabular output column collision")
        structural = [k.column for k in keys] + list(field_columns) + [c for c, _ in values]
        if len(set(structural)) != len(structural):
            raise ValueError("row, field and value columns must be disjoint")
        drops = tuple(_normalize_column(c) for c in _string_tuple(raw.get("drop_columns", []), "drop_columns"))
        if set(drops) & set(structural):
            raise ValueError("drop_columns cannot remove structural columns")
        missing = raw.get("missing_fields", "preserve")
        unknown = raw.get("unknown_fields", "preserve")
        if missing not in {"preserve", "null", "reject"} or unknown not in {"preserve", "reject"}:
            raise ValueError("unsupported missing_fields or unknown_fields mode")
        where = []
        for col, condition in _mapping(raw.get("where", {}), "tabular.where").items():
            condition = _mapping(condition, "tabular.where condition")
            _reject_unknown(condition, {"in", "exists"}, "tabular.where condition")
            if not condition or ("exists" in condition and not isinstance(condition["exists"], bool)):
                raise ValueError("where requires in and/or a boolean exists")
            if "in" in condition and (not isinstance(condition["in"], list) or not condition["in"]):
                raise ValueError("where.in must be a nonempty list")
            where.append((_normalize_column(col), condition.get("exists"),
                          tuple(_normalize_cell(v) for v in condition["in"]) if "in" in condition else None))
        return cls(keys, field_columns, values, tuple(fields), drops, missing, unknown, tuple(where))


def resolve_single_value_alias(result, rule):
    """Resolve an ignored value-column name only for unambiguous long tables.

    Identity column names and their coordinates must already be present. Never
    infer among multiple remaining columns, reinterpret an existing wide measure,
    or choose a value column by proximity to the expected answer.
    """
    from .results import NormalizedResult, MISSING_CELL, NULL_CELL, _finite_decimal
    if len(rule.value_columns) != 1 or rule.where or not result.rows:
        return result
    columns = result.columns
    if len(set(columns)) != len(columns):
        return result
    value_column = rule.value_columns[0][0]
    identity = [key.column for key in rule.row_keys] + list(rule.field_columns)
    if value_column in columns or not all(column in columns for column in identity):
        return result
    candidates = [column for column in columns
                  if column not in identity and column not in rule.drop_columns]
    wide_fields = {template.replace("{field}", field)
                   for _, field in rule.fields for _, template in rule.value_columns}
    if len(candidates) != 1 or candidates[0] in wide_fields:
        return result
    indexes = {column: i for i, column in enumerate(columns)}
    coordinates = [tuple(row[indexes[column]] for column in identity) for row in result.rows]
    if len(set(coordinates)) != len(coordinates) or any(
        value in {MISSING_CELL, NULL_CELL} for coordinate in coordinates for value in coordinate
    ):
        return result
    values = [row[indexes[candidates[0]]] for row in result.rows]
    numeric = [value for value in values if value != NULL_CELL]
    if not numeric or any(_finite_decimal(value) is None for value in numeric):
        return result
    renamed = tuple(value_column if column == candidates[0] else column for column in columns)
    return NormalizedResult(renamed, result.rows, result.text, result.structured)


def apply_tabular(result, rule):
    from .results import (NormalizedResult, MISSING_CELL, NULL_CELL,
                          _convert_window_boundary, _normalize_column)
    columns = result.columns
    if len(set(columns)) != len(columns):
        return result, "ambiguous duplicate input columns after aliases"
    required = [k.column for k in rule.row_keys] + list(rule.field_columns) + [c for c, _ in rule.value_columns]
    if not all(c in columns for c in required):
        # Different Flux tables may each expose only one of the declared wide
        # measures. Their union has MISSING cells, whereas a single pivot table
        # has NULL cells. Honor the explicitly requested equivalence on known
        # measure columns only; never invent a missing column or fill tag keys.
        wide_fields = {template.replace("{field}", field)
                       for _, field in rule.fields for _, template in rule.value_columns}
        key_columns = [key.output for key in rule.row_keys]
        if rule.missing_fields == "null" and wide_fields and all(c in columns for c in key_columns):
            indexes = {c: i for i, c in enumerate(columns)}
            measures = {indexes[c] for c in wide_fields if c in indexes}
            keys = [indexes[c] for c in key_columns]
            rows = tuple(tuple(NULL_CELL if i in measures and value == MISSING_CELL else value
                               for i, value in enumerate(row))
                         if all(row[i] != MISSING_CELL for i in keys)
                         and any(row[i] != MISSING_CELL for i in measures) else row
                         for row in result.rows)
            return NormalizedResult(columns, rows, result.text, True), ""
        return result, ""  # Already wide; ordinary focused-column matching remains authoritative.
    indexes = {c: i for i, c in enumerate(columns)}
    extra = [c for c in columns if c not in required and c not in rule.drop_columns]
    key_names = [k.output for k in rule.row_keys] + extra
    if len(set(key_names)) != len(key_names):
        return result, "row key output collides with preserved identity"
    declared = dict(rule.fields)
    output_fields = [template.replace("{field}", f) for _, f in rule.fields for _, template in rule.value_columns]
    owners = {template.replace("{field}", f): (key, col) for key, f in rule.fields for col, template in rule.value_columns}
    groups = {}
    sequence = []
    passthrough = []
    selected = 0
    def cell(row, column):
        return row[indexes[column]] if column in indexes else MISSING_CELL
    for row in result.rows:
        applicable = True
        for column, exists, allowed in rule.where:
            value = cell(row, column)
            present = value != MISSING_CELL
            if (exists is not None and present != exists) or (allowed is not None and value not in allowed):
                applicable = False
        field_key = tuple(cell(row, c) for c in rule.field_columns)
        # Mixed result branches have an absent field coordinate, not a long row.
        if not applicable or any(v in {MISSING_CELL, NULL_CELL} for v in field_key):
            sequence.append(("row", len(passthrough)))
            passthrough.append(dict(zip(columns, row)))
            continue
        selected += 1
        field = declared.get(field_key)
        if field is None:
            if rule.unknown_fields == "reject":
                return result, f"undeclared field coordinate: {field_key!r}"
            field = _normalize_column(field_key[0] if len(field_key) == 1 else json.dumps(field_key, ensure_ascii=False))
        key_values = []
        for key in rule.row_keys:
            value = cell(row, key.column)
            if value == MISSING_CELL:
                return result, f"missing row identity {key.column!r}"
            if key.window_boundary:
                value = _convert_window_boundary(value, key.window_boundary)
                if value is None:
                    return result, "invalid timestamp for window boundary conversion"
            key_values.append(value)
        key_values.extend(cell(row, c) for c in extra)
        key = tuple(key_values)
        if key not in groups:
            groups[key] = {}
            sequence.append(("group", key))
        for input_column, template in rule.value_columns:
            out = template.replace("{field}", field)
            if out in key_names:
                return result, f"value column collides with row identity: {out!r}"
            # Different source coordinates must never collapse through normalization.
            coordinate = (field_key, input_column)
            if out in owners and owners[out] != coordinate:
                return result, f"field names collide at {out!r}"
            owners[out] = coordinate
            if out in groups[key]:
                return result, f"duplicate coordinate for {key!r}/{out!r}"
            groups[key][out] = cell(row, input_column)
            if out not in output_fields:
                output_fields.append(out)
    if result.rows and not selected:
        return result, ""  # Preserve an unrelated branch, including its row count.
    canonical = key_names + output_fields
    if len(set(canonical)) != len(canonical):
        return result, "duplicate canonical column"
    for row in passthrough:
        for c in row:
            if c not in canonical and row[c] != MISSING_CELL:
                canonical.append(c)
    rows = []
    for kind, identity in sequence:
        if kind == "row":
            values = passthrough[identity]
        else:
            values = dict(zip(key_names, identity))
            measures = groups[identity]
            for c in output_fields:
                value = measures.get(c, MISSING_CELL)
                if value == MISSING_CELL and rule.missing_fields == "reject":
                    return result, f"missing field at {identity!r}/{c!r}"
                values[c] = NULL_CELL if value == MISSING_CELL and rule.missing_fields == "null" else value
        rows.append(tuple(values.get(c, MISSING_CELL) for c in canonical))
    return NormalizedResult(tuple(canonical), tuple(rows), result.text, True), ""
