"""Opt-in, identity-preserving long/wide equivalence.

Existing reshape objects are binding hints in this mode, never a second
transformation. No numerical matching is used to infer field identities.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from . import results as r
from .tabular_reshape import TabularRule

VERSION = 'pivot-equivalence-v2'
PAIRS = (('_field', '_value'), ('metric', 'value'), ('field', 'value'), ('__metric', '__value'))

def identity_text(value):
    return getattr(value, 'source_text', str(value))

def parse_binding_hint(value):
    token = r._PRESERVE_IDENTITY_TEXT.set(True)
    try:
        return TabularRule.from_raw(value) if isinstance(value, dict) and value.get('type') == 'tabular' else r.LongToWideRule.from_raw(value)
    finally:
        r._PRESERVE_IDENTITY_TEXT.reset(token)


class BindingError(ValueError):
    pass


@dataclass
class Contract:
    key_rules: tuple
    categories: tuple[str, ...]
    measures: tuple[str, ...]
    mapping: dict[str, tuple[tuple[str, ...], str]]
    drops: tuple[str, ...] = ()

    @property
    def keys(self):
        return tuple(k.output for k in self.key_rules)


def compile_hint(rule) -> Contract:
    if isinstance(rule, TabularRule):
        if rule.where:
            raise BindingError('conditional reshape branches require an explicit complete binding')
        cats, values, fields, drops = rule.field_columns, rule.value_columns, rule.fields, rule.drop_columns
    else:
        cats, values = (rule.field_column,), ((rule.value_column, '{field}'),)
        fields, drops = tuple(((k,), v) for k, v in rule.fields), ()
    mapping = {}
    for category, label in fields:
        for measure, template in values:
            header = r._normalize_column(template.replace('{field}', label))
            if header in mapping:
                raise BindingError('ambiguous metric header')
            mapping[header] = (tuple(identity_text(value) for value in category), measure)
    if not mapping:
        raise BindingError('no explicit metric identity binding')
    contract = Contract(rule.row_keys, cats, tuple(v for v, _ in values), mapping, drops)
    if set(contract.keys) & set(mapping):
        raise BindingError('metric identity collides with retained dimension')
    return contract


def prepare(table, c):
    required = tuple(k.column for k in c.key_rules) + c.categories + c.measures
    if not all(x in table.columns for x in required):
        return table
    columns = list(table.columns)
    rows = [list(row) for row in table.rows]
    for key in c.key_rules:
        idx = columns.index(key.column)
        columns[idx] = key.output
        if key.window_boundary:
            for row in rows:
                shifted = r._convert_window_boundary(row[idx], key.window_boundary)
                if shifted is None:
                    raise BindingError('unrecognized window boundary timestamp')
                row[idx] = shifted
    if len(columns) != len(set(columns)):
        raise BindingError('retained dimensions collide')
    return r.NormalizedResult(tuple(columns), tuple(map(tuple, rows)), table.text, True)


def shape(table, c, excluded):
    columns = set(table.columns)
    ignored = set(excluded) | set(c.drops)
    required = set(c.keys + c.categories + c.measures)
    if required <= columns:
        # A forgotten event/entity/time column must not disappear.
        if columns - required - ignored:
            raise BindingError('unmapped long-table identity or answer column')
        return 'long'
    generic = set(c.keys + ('__metric', '__value'))
    if generic <= columns:
        if columns - generic - ignored:
            raise BindingError('unmapped generic-long identity or answer column')
        return 'generic'
    if not set(c.keys) <= columns:
        raise BindingError('retained dimensions missing')
    metrics = columns - set(c.keys) - ignored
    if not metrics or metrics - set(c.mapping):
        raise BindingError('unbound wide column')
    return 'wide'


def infer(expected, actual, excluded):
    """Only named field/value layouts; all other columns are retained keys."""
    choices = []
    for gold_long in (True, False):
        long = expected if gold_long else actual
        wide = actual if gold_long else expected
        for category, measure in PAIRS:
            if category not in long.columns or measure not in long.columns:
                continue
            if category in excluded or measure in excluded:
                continue
            keys = tuple(c for c in long.columns if c not in (category, measure) and c not in excluded)
            if not set(keys) <= set(wide.columns):
                continue
            if gold_long:
                values = {identity_text(row[long.columns.index(category)]) for row in long.rows}
                if any(v in (r.NULL_CELL, r.MISSING_CELL) for v in values):
                    raise BindingError('missing category identity')
                mapping = {}
                for value in values:
                    header = r._normalize_column(str(value))
                    if header in mapping or header in keys:
                        raise BindingError('category identities collide in wide headers')
                    mapping[header] = ((value,), measure)
            else:
                # Only gold headers define allowed identities, never prediction values.
                headers = [col for col in expected.columns if col not in keys and col not in excluded]
                mapping = {col: ((col,), measure) for col in headers}
            if mapping:
                c = Contract(tuple(r.ReshapeKey(k, k) for k in keys), (category,), (measure,), mapping)
                try:
                    shape(expected, c, excluded); shape(actual, c, excluded)
                except BindingError:
                    continue
                choices.append(c)
    if len(choices) != 1:
        raise BindingError('no unique complete field/value identity binding')
    return choices[0]


def facts(table, c, excluded, temporal_columns):
    layout = shape(table, c, excluded)
    records, sequence = {}, []
    inverse = {identity: header for header, identity in c.mapping.items()}
    if len(inverse) != len(c.mapping):
        raise BindingError('multiple headers for one metric identity')

    def put(keys, metric, value):
        if metric in excluded or value == r.MISSING_CELL:
            return
        # Preserve identifier spelling (including leading zeroes); time conversion
        # requires temporal evidence in this retained column, not numeric values.
        identity = []
        for column, key in zip(c.keys, keys):
            ns = r._comparison_timestamp_ns(key) if column in temporal_columns else None
            identity.append(('time', ns) if ns is not None else ('identity', identity_text(key)))
        coordinate = (tuple(identity), metric)
        if coordinate in records:
            raise BindingError('duplicate coordinate; aggregation is not permitted')
        records[coordinate] = value
        sequence.append(coordinate)

    for row in table.rows:
        d = dict(zip(table.columns, row))
        keys = [d[k] for k in c.keys]
        if any(key == r.MISSING_CELL for key in keys):
            raise BindingError('missing retained identity')
        if layout == 'long':
            category = tuple(identity_text(d[col]) for col in c.categories)
            for measure in c.measures:
                header = inverse.get((category, measure))
                if header is None:
                    raise BindingError('unknown category or metric identity')
                put(keys, header, d[measure])
        elif layout == 'generic':
            header = identity_text(d['__metric'])
            if header not in c.mapping:
                raise BindingError('unknown generic metric identity')
            put(keys, header, d['__value'])
        else:
            for header in table.columns:
                if header not in c.keys and header not in excluded and header not in c.drops:
                    put(keys, header, d[header])
    return records, sequence, layout


def check_order(a, order, b, border, c, policy, gs, ps):
    if policy.rows.mode == 'unordered':
        return True, 'unordered'
    metrics = sorted({m for k, m in a} | {m for k, m in b})
    columns = c.keys + tuple(metrics)

    def restore(records, seq):
        keys = list(dict.fromkeys(k for k, m in seq if (k, m) in records))
        rows = {key: tuple(r._TemporalCell(value) if kind == 'time' else value for kind, value in key)
                + tuple(records.get((key, m), r.MISSING_CELL) for m in metrics) for key in keys}
        return keys, rows

    ak, ar = restore(a, order); bk, br = restore(b, border)
    ok, why = r._compare_rows(columns, tuple(ar[k] for k in ak), tuple(br[k] for k in bk), policy)
    if not ok:
        return False, why
    for records, seq, layout, rows in ((a, order, gs, ar), (b, border, ps, br)):
        if layout == 'wide':
            continue
        for metric in metrics:
            trace = [k for k, m in seq if m == metric and (k, m) in records]
            visible = set(trace)
            ok, why = r._compare_rows(columns, tuple(ar[k] for k in ak if k in visible),
                                     tuple(rows[k] for k in trace), policy)
            if not ok:
                return False, 'metric stream order: ' + why
    return True, 'logical row order matches'


def compare_contract(gold, pred, c, policy):
    gold, pred = prepare(gold, c), prepare(pred, c)
    temporal = {col for col in c.keys if any(col in t.columns and any(
        isinstance(row[t.columns.index(col)], r._TemporalCell) for row in t.rows) for t in (gold, pred))}
    a, order, gs = facts(gold, c, policy.columns.exclude, temporal)
    b, border, ps = facts(pred, c, policy.columns.exclude, temporal)
    if gs in ('long', 'generic') and ps == 'wide':
        knownkeys = {k for k, m in a}; knownmetrics = {m for k, m in a}
        for coordinate in list(b):
            if coordinate not in a and b[coordinate] == r.NULL_CELL and coordinate[0] in knownkeys and coordinate[1] in knownmetrics:
                del b[coordinate]
    if a.keys() != b.keys():
        return False, 'pivot coordinates differ'
    for coordinate, value in a.items():
        if not r._cells_equal(value, b[coordinate], coordinate[1], policy.values):
            return False, 'pivot value differs at ' + str(coordinate)
    ok, why = check_order(a, order, b, border, c, policy, gs, ps)
    return (True, 'pivot identity facts match') if ok else (False, why)


def projection_inputs(expected, actual, policy):
    """Keep structural inputs even when their output names are excluded."""
    contracts = []
    structural = {"__metric", "__value"}
    for hint in policy.normalization.reshape:
        try:
            contract = compile_hint(hint)
        except BindingError:
            continue
        contracts.append(contract)
        structural.update(k.column for k in contract.key_rules)
        structural.update(contract.keys + contract.categories + contract.measures)
    ignored = set(policy.columns.exclude)
    if contracts:
        ignored.update(set.intersection(*(set(c.drops) for c in contracts)))
    ignored.difference_update(structural)
    return (r._drop_columns(expected, ignored), r._drop_columns(actual, ignored),
            contracts, structural)


def project_long_prediction(expected, actual, policy, contracts, structural):
    """Retry a declared wide/long binding without incidental prediction tags.

    Require the full physical signature. Never discard a known answer column,
    combine rows, or select a binding based on the values it would produce.
    """
    candidates = set()
    columns = set(actual.columns)
    known = structural.union(*(c.mapping for c in contracts))
    for c in contracts:
        try:
            if shape(prepare(expected, c), c, policy.columns.exclude) != "wide":
                continue
        except BindingError:
            continue
        native = {k.column for k in c.key_rules} | set(c.categories + c.measures)
        generic = set(c.keys) | {"__metric", "__value"}
        for required in (native, generic):
            extra = columns - required
            if required <= columns and extra and not extra & known:
                candidates.add(frozenset(extra))
    if len(candidates) != 1:
        return None
    projected = r._drop_columns(actual, candidates.pop())
    # Reuse the normal binding, unique-coordinate, value and ordering checks.
    return compare_auto(expected, projected, policy)


def compare_auto(expected, actual, policy):
    """None means ordinary comparison; conversion failure never falls back."""
    try:
        if any(len(t.columns) != len(set(t.columns)) for t in (expected, actual)):
            raise BindingError('duplicate normalized column names')
        hints = policy.normalization.reshape
        if not hints:
            # Same physical schema is not evidence that a pivot is needed.
            # Leave duplicates, aliases, sorting, nulls and tolerances untouched.
            if set(expected.columns) - set(policy.columns.exclude) == set(actual.columns) - set(policy.columns.exclude):
                return None
            if not any(a in t.columns and b in t.columns for t in (expected, actual) for a, b in PAIRS):
                return None
            if not expected.rows or not actual.rows:
                return None
            c = infer(expected, actual, policy.columns.exclude)
        else:
            candidates = []
            for hint in hints:
                c = compile_hint(hint)
                try:
                    shape(prepare(expected, c), c, policy.columns.exclude)
                    shape(prepare(actual, c), c, policy.columns.exclude)
                except BindingError:
                    continue
                candidates.append(c)
            if not candidates:
                raise BindingError('no declared binding covers all reference and prediction columns')
            # Several alternative input spellings may share identical facts;
            # different semantic contracts are never tried until values match.
            # When both tables already expose named output metrics, different
            # declared input layouts do not create ambiguous output identities.
            if set(expected.columns) == set(actual.columns) and all(
                shape(prepare(expected, c), c, policy.columns.exclude) == 'wide'
                and shape(prepare(actual, c), c, policy.columns.exclude) == 'wide' for c in candidates):
                # Use the first declared complete contract without inspecting
                # values. Retained IDs still compare exactly, not by tolerance.
                return compare_contract(expected, actual, candidates[0], policy)
            signatures = set()
            for c in candidates:
                native_long = any(shape(prepare(t, c), c, policy.columns.exclude) == 'long' for t in (expected, actual))
                signatures.add((c.keys, tuple(sorted(c.mapping)), tuple(sorted(c.mapping.items())) if native_long else None))
            if len(signatures) != 1:
                raise BindingError('ambiguous alternative identity bindings')
            c = candidates[0]
        return compare_contract(expected, actual, c, policy)
    except (ValueError, KeyError) as exc:
        return False, 'pivot binding: ' + str(exc)


def preview(raw: str, policy) -> dict[str, Any]:
    t = r.normalize_output(raw, policy.profile)
    if not t.structured:
        raise BindingError('Reference output is not a structured table')
    t = r.NormalizedResult(tuple(r._normalize_column(c) for c in t.columns), t.rows, t.text, True)
    t = r._apply_column_aliases(t, policy.columns.aliases)
    t = r._apply_value_aliases(t, policy.values.aliases)
    result = {'input': {'columns': list(t.columns), 'rows': [list(row) for row in t.rows[:20]], 'total_rows': len(t.rows)},
              'version': VERSION, 'mode': 'auto', 'binding_hints': len(policy.normalization.reshape)}
    result['detail'] = 'Existing mappings retained as identity hints.' if policy.normalization.reshape else 'Automatic mapping is checked against both complete output schemas during comparison.'
    return result
