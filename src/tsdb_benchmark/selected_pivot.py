"""Selection-based pivot comparison (approved reference-absent NULL padding).

Only coordinate identity is structural. Measure values use the existing value
policy; never infer column identity from matching measure values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from . import results as r

VERSION = "selected-pivot-v1.1-temporal-keys"


class PivotError(ValueError):
    pass


@dataclass(frozen=True)
class PivotRule:
    keys: tuple[r.ReshapeKey, ...]
    categories: tuple[str, ...]
    values: tuple[str, ...]
    labels: tuple[tuple[tuple[str, ...], str], ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> "PivotRule":
        raw = r._mapping(raw, "normalization.pivot")
        r._reject_unknown(raw, {"keys", "categories", "values", "labels"}, "normalization.pivot")
        keys = raw.get("keys", [])
        if not isinstance(keys, list):
            raise ValueError("pivot.keys must be a list")
        parsed_keys = tuple(r.ReshapeKey.from_raw(k) for k in keys)
        categories = tuple(r._normalize_column(c) for c in r._string_tuple(raw.get("categories", []), "pivot.categories"))
        values = tuple(r._normalize_column(c) for c in r._string_tuple(raw.get("values", []), "pivot.values"))
        names = [k.column for k in parsed_keys] + list(categories) + list(values)
        if not categories or not values or any(not n for n in names) or len(names) != len(set(names)):
            raise ValueError("pivot requires distinct retained, category and value columns")
        outputs = [k.output for k in parsed_keys]
        if len(outputs) != len(set(outputs)) or set(outputs) & set(categories + values):
            raise ValueError("pivot retained output columns must be unique")
        labels = raw.get("labels", [])
        if not isinstance(labels, list):
            raise ValueError("pivot.labels must be a list of existing explicit label mappings")
        parsed = []
        for entry in labels:
            entry = r._mapping(entry, "pivot.labels entry")
            r._reject_unknown(entry, {"key", "output"}, "pivot.labels entry")
            key = entry.get("key")
            if not isinstance(key, list) or len(key) != len(categories) or not isinstance(entry.get("output"), str) or not entry['output'].strip():
                raise ValueError("pivot label requires a category tuple and output name")
            parsed.append((tuple(r._normalize_cell(v) for v in key), r._normalize_column(entry['output'])))
        if len({k for k, _ in parsed}) != len(parsed):
            raise ValueError("pivot label category keys must be unique")
        return cls(parsed_keys, categories, values, tuple(parsed))

    @property
    def retained(self) -> tuple[str, ...]:
        return tuple(k.output for k in self.keys)


def prepare(table: r.NormalizedResult, rule: PivotRule, policy: r.MatchPolicy) -> r.NormalizedResult:
    protected = {k.column for k in rule.keys} | set(rule.retained + rule.categories + rule.values)
    table = r._drop_columns(table, tuple(c for c in policy.columns.exclude if c not in protected))
    required = tuple(k.column for k in rule.keys) + rule.categories + rule.values
    if not all(c in table.columns for c in required):
        return table
    columns = list(table.columns)
    rows = [list(row) for row in table.rows]
    for key in rule.keys:
        index = columns.index(key.column)
        columns[index] = key.output
        if key.window_boundary:
            for row in rows:
                shifted = r._convert_window_boundary(row[index], key.window_boundary)
                if shifted is None:
                    raise PivotError("window boundary value is not a recognized timestamp")
                row[index] = shifted
    if len(columns) != len(set(columns)):
        raise PivotError("pivot retained output collides with another column")
    return r.NormalizedResult(tuple(columns), tuple(tuple(row) for row in rows), table.text, True)


def title(cat: tuple[str, ...], metric: str, rule: PivotRule) -> str:
    label = dict(rule.labels).get(cat)
    if len(rule.values) == 1 and len(cat) == 1:
        return str(label if label is not None else cat[0])
    return json.dumps([list(cat), metric], ensure_ascii=False, separators=(",", ":"))


def bindings_from_long(table: r.NormalizedResult, rule: PivotRule) -> dict:
    if all(c in table.columns for c in rule.categories + rule.values):
        cats = {tuple(row[table.columns.index(c)] for c in rule.categories) for row in table.rows}
    elif rule.labels:
        cats = dict(rule.labels)
    else:
        raise PivotError("binding: no category-labelled reference; select named columns or explicit existing aliases")
    bindings = {}
    for cat in cats:
        for metric in rule.values:
            header = r._normalize_column(title(cat, metric, rule))
            if header in rule.retained or header in bindings and bindings[header] != (cat, metric):
                raise PivotError("binding: generated header collision")
            bindings[header] = (cat, metric)
    return bindings


def temporal_retained_columns(rule: PivotRule, *tables: r.NormalizedResult) -> frozenset[str]:
    # Match the existing comparator's per-column temporal context. Bare numeric
    # keys alone never opt in, and category identity remains exact.
    return frozenset(
        column for column in rule.retained
        if any(column in table.columns and any(
            isinstance(row[table.columns.index(column)], r._TemporalCell)
            for row in table.rows
        ) for table in tables)
    )


def coordinates(table: r.NormalizedResult, rule: PivotRule, binding: dict,
                temporal_columns: frozenset[str] = frozenset()):
    required = rule.retained + rule.categories + rule.values
    records, order = {}, []

    def put(keys, cats, metric, value):
        retained = tuple(r._contextual_cell_key(value, column in temporal_columns)
                         for column, value in zip(rule.retained, keys))
        key = (retained, tuple(map(r._exact_cell_key, cats)), metric)
        if key in records:
            raise PivotError("duplicate coordinate; aggregation is not permitted")
        records[key] = value
        order.append(key)

    if all(c in table.columns for c in required):
        for row in table.rows:
            d = dict(zip(table.columns, row))
            for metric in rule.values:
                put([d[c] for c in rule.retained], [d[c] for c in rule.categories], metric, d[metric])
        return records, order, "long"
    if not all(c in table.columns for c in rule.retained):
        raise PivotError("binding: retained columns missing")
    measures = [c for c in table.columns if c not in rule.retained]
    if any(c not in binding for c in measures):
        raise PivotError("binding: unknown wide column; cannot distinguish a new category from an extra column")
    if not measures:
        raise PivotError("binding: no wide value columns")
    for row in table.rows:
        d = dict(zip(table.columns, row))
        for col in measures:
            cats, metric = binding[col]
            put([d[c] for c in rule.retained], cats, metric, d[col])
    return records, order, "wide"


def compare_selected(expected: r.NormalizedResult, actual: r.NormalizedResult,
                     rule: PivotRule, policy: r.MatchPolicy) -> tuple[bool, str]:
    try:
        gold, pred = prepare(expected, rule, policy), prepare(actual, rule, policy)
        source = gold if all(c in gold.columns for c in rule.categories + rule.values) else pred
        bindings = bindings_from_long(source, rule)
        temporal_columns = temporal_retained_columns(rule, gold, pred)
        gr, go, gs = coordinates(gold, rule, bindings, temporal_columns)
        ar, ao, shape = coordinates(pred, rule, bindings, temporal_columns)
        ignored = 0
        if gs == "long" and shape == "wide":
            known_rows, known_categories = {k[0] for k in gr}, {k[1] for k in gr}
            padding = [k for k, v in ar.items() if k not in gr and v == r.NULL_CELL
                       and k[0] in known_rows and k[1] in known_categories and k[2] in rule.values]
            for key in padding:
                del ar[key]
            ignored = len(padding)
        if gr.keys() != ar.keys():
            return False, "pivot coordinates differ (missing/extra key, category or metric)"
        for key, value in gr.items():
            if not r._cells_equal(value, ar[key], key[2], policy.values):
                return False, "pivot value differs at " + str(key)
        if policy.rows.mode == "sorted" and all(o.column in rule.retained for o in policy.rows.order_by):
            indexes = [(pred.columns.index(o.column), o) for o in policy.rows.order_by]
            if not r._is_sorted(pred.rows, indexes):
                return False, "pivot retained keys not sorted"
            if policy.rows.ties == "strict" and gs != shape:
                return False, "pivot cannot preserve strict cross-shape tie order"
            if policy.rows.ties == "strict" and go != ao:
                return False, "pivot strict tie coordinate order differs"
        elif policy.rows.mode != "unordered":
            if gs != shape:
                return False, "pivot cross-shape ordering is not representable; retain the original ranked layout"
            if set(gold.columns) != set(pred.columns):
                return False, "pivot ordered layouts require the same named columns"
            projected = tuple(tuple(row[pred.columns.index(c)] for c in gold.columns) for row in pred.rows)
            ok, reason = r._compare_rows(gold.columns, gold.rows, projected, policy)
            if not ok:
                return False, reason
        if policy.columns.mode == "exact" and gs == shape and set(gold.columns) != set(pred.columns):
            return False, "pivot exact columns differ"
        return True, f"selected pivot coordinates match; ignored {ignored} reference-absent NULL padding cells"
    except (PivotError, ValueError) as exc:
        return False, str(exc)


def preview(raw: str, policy: r.MatchPolicy) -> dict:
    table = r.normalize_output(raw, policy.profile)
    if not table.structured:
        raise PivotError("Reference output is not a structured table")
    table = r.NormalizedResult(tuple(r._normalize_column(c) for c in table.columns), table.rows, table.text, True)
    table = r._apply_column_aliases(table, policy.columns.aliases)
    table = r._apply_value_aliases(table, policy.values.aliases)
    if len(table.columns) != len(set(table.columns)):
        raise PivotError("colliding column names")
    visible = {"columns":list(table.columns), "rows":[list(row) for row in table.rows[:20]], "total_rows":len(table.rows)}
    rule = policy.normalization.pivot
    if rule is None:
        return {"input":visible}
    prepared = prepare(table, rule, policy)
    binding = bindings_from_long(prepared, rule)
    coords, order, shape = coordinates(prepared, rule, binding)
    # Preview is a sample, not a validation shortcut. Validate every coordinate.
    groups = {}
    if shape == "long":
        for row in prepared.rows:
            d = dict(zip(prepared.columns, row))
            keys = tuple(d[k] for k in rule.retained)
            group = groups.setdefault(keys, {})
            cats = tuple(d[c] for c in rule.categories)
            for metric in rule.values:
                group[r._normalize_column(title(cats, metric, rule))] = d[metric]
        headers = list(rule.retained) + list(binding)
        rows = [list(keys) + [values.get(h, r.NULL_CELL) for h in binding] for keys, values in groups.items()]
    else:
        headers, rows = list(prepared.columns), [list(row) for row in prepared.rows]
    return {"input":visible, "preview":{"columns":headers, "rows":rows[:20], "total_rows":len(rows)},
            "coordinate_count":len(coords), "layout":shape, "version":VERSION}
