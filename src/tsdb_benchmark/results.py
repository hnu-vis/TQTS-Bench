from __future__ import annotations

from contextvars import ContextVar
from . import resource_guard
import calendar
import csv
import io
import json
import re
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable, Iterator


# These sentinels cannot be produced by the text normalizer.  They let the
# matcher keep the three states that matter for time-series answers separate:
# a present NULL, an absent field/label, and a numeric zero.
NULL_CELL = "\ue000NULL"
MISSING_CELL = "\ue000MISSING"


_PRESERVE_IDENTITY_TEXT = ContextVar("pivot_identity_text", default=False)

class _SourceCell(str):
    def __new__(cls, normalized, source_text):
        cell = str.__new__(cls, normalized)
        cell.source_text = source_text
        return cell


class _TemporalCell(str):
    """A display-compatible cell that retains its exact UTC instant."""

    epoch_ns: int

    def __new__(cls, epoch_ns: int) -> "_TemporalCell":
        cell = str.__new__(cls, _format_timestamp_ns(epoch_ns))
        cell.epoch_ns = epoch_ns
        return cell


@dataclass(frozen=True)
class NormalizedResult:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    text: str
    structured: bool


@dataclass(frozen=True)
class OrderBy:
    column: str
    direction: str = "asc"
    nulls: str = "last"

    @classmethod
    def from_raw(cls, raw: Any) -> "OrderBy":
        if isinstance(raw, str):
            return cls(column=_normalize_column(raw))
        raw = _mapping(raw, "rows.order_by entry")
        _reject_unknown(raw, {"column", "direction", "nulls"}, "rows.order_by entry")
        column = raw.get("column")
        if not column:
            raise ValueError("rows.order_by entry requires column")
        direction = str(raw.get("direction", "asc")).strip().lower()
        nulls = str(raw.get("nulls", "last")).strip().lower()
        if direction not in {"asc", "desc"}:
            raise ValueError(f"unsupported order direction: {direction!r}")
        if nulls not in {"first", "last"}:
            raise ValueError(f"unsupported NULL ordering: {nulls!r}")
        return cls(_normalize_column(str(column)), direction, nulls)


@dataclass(frozen=True)
class NumericTolerance:
    absolute: Decimal = Decimal("0")
    relative: Decimal = Decimal("0")

    @classmethod
    def from_raw(cls, raw: Any, context: str) -> "NumericTolerance":
        raw = _mapping(raw, context)
        _reject_unknown(raw, {"absolute_tolerance", "relative_tolerance"}, context)
        try:
            absolute = Decimal(str(raw.get("absolute_tolerance", 0)))
            relative = Decimal(str(raw.get("relative_tolerance", 0)))
        except InvalidOperation as exc:
            raise ValueError(f"{context} contains an invalid tolerance") from exc
        if not absolute.is_finite() or not relative.is_finite() or absolute < 0 or relative < 0:
            raise ValueError(f"{context} tolerances must be finite and non-negative")
        return cls(absolute=absolute, relative=relative)


@dataclass(frozen=True)
class NumericPolicy:
    default: NumericTolerance = NumericTolerance()
    by_column: tuple[tuple[str, NumericTolerance], ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> "NumericPolicy":
        raw = _mapping(raw, "values.numeric")
        _reject_unknown(
            raw,
            {"absolute_tolerance", "relative_tolerance", "by_column"},
            "values.numeric",
        )
        default = NumericTolerance.from_raw(
            {key: raw[key] for key in ("absolute_tolerance", "relative_tolerance") if key in raw},
            "values.numeric",
        )
        by_column_raw = _mapping(raw.get("by_column", {}), "values.numeric.by_column")
        by_column = tuple(
            (
                _normalize_column(str(column)),
                NumericTolerance.from_raw(value, f"values.numeric.by_column.{column}"),
            )
            for column, value in by_column_raw.items()
        )
        return cls(default=default, by_column=by_column)

    def for_column(self, column: str) -> NumericTolerance:
        return dict(self.by_column).get(column, self.default)


@dataclass(frozen=True)
class ColumnPolicy:
    mode: str = "gold_subset"
    names: str = "ignore"
    exclude: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> "ColumnPolicy":
        raw = _mapping(raw, "columns")
        _reject_unknown(raw, {"mode", "names", "exclude", "aliases"}, "columns")
        mode = str(raw.get("mode", "gold_subset")).strip().lower()
        names = str(raw.get("names", "ignore")).strip().lower()
        if mode not in {"exact", "gold_subset"}:
            raise ValueError(f"unsupported columns.mode: {mode!r}")
        if names not in {"strict", "ignore"}:
            raise ValueError(f"unsupported columns.names: {names!r}")
        exclude = _string_tuple(raw.get("exclude", ()), "columns.exclude")
        aliases_raw = _mapping(raw.get("aliases", {}), "columns.aliases")
        aliases = tuple(
            (_normalize_column(str(source)), _normalize_column(str(target)))
            for source, target in aliases_raw.items()
        )
        return cls(
            mode=mode,
            names=names,
            exclude=tuple(_normalize_column(value) for value in exclude),
            aliases=aliases,
        )


@dataclass(frozen=True)
class RowPolicy:
    mode: str = "unordered"
    partition_by: tuple[str, ...] = ()
    order_by: tuple[OrderBy, ...] = ()
    ties: str = "unordered"

    @classmethod
    def from_raw(cls, raw: Any) -> "RowPolicy":
        raw = _mapping(raw, "rows")
        _reject_unknown(raw, {"mode", "partition_by", "order_by", "ties"}, "rows")
        mode = str(raw.get("mode", "unordered")).strip().lower()
        ties = str(raw.get("ties", "unordered")).strip().lower()
        if mode not in {"ordered", "unordered", "sorted", "partitioned"}:
            raise ValueError(f"unsupported rows.mode: {mode!r}")
        if ties not in {"strict", "unordered"}:
            raise ValueError(f"unsupported rows.ties: {ties!r}")
        partition_by = tuple(
            _normalize_column(value)
            for value in _string_tuple(raw.get("partition_by", ()), "rows.partition_by")
        )
        order_raw = raw.get("order_by", ())
        if not isinstance(order_raw, (list, tuple)):
            raise ValueError("rows.order_by must be a list")
        order_by = tuple(OrderBy.from_raw(value) for value in order_raw)
        if mode in {"sorted", "partitioned"} and not order_by:
            raise ValueError(f"rows.mode {mode!r} requires rows.order_by")
        if mode == "partitioned" and not partition_by:
            raise ValueError("rows.mode 'partitioned' requires rows.partition_by")
        if mode != "partitioned" and partition_by:
            raise ValueError("rows.partition_by is only valid for partitioned mode")
        return cls(mode=mode, partition_by=partition_by, order_by=order_by, ties=ties)


@dataclass(frozen=True)
class ValuePolicy:
    numeric: NumericPolicy = NumericPolicy()
    timestamps: str = "normalize"
    nulls: str = "strict"
    aliases: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> "ValuePolicy":
        raw = _mapping(raw, "values")
        _reject_unknown(raw, {"numeric", "timestamps", "nulls", "aliases"}, "values")
        timestamps = str(raw.get("timestamps", "normalize")).strip().lower()
        nulls = str(raw.get("nulls", "strict")).strip().lower()
        if timestamps != "normalize":
            raise ValueError(f"unsupported values.timestamps: {timestamps!r}")
        if nulls != "strict":
            raise ValueError("values.nulls only supports 'strict'")
        aliases_raw = _mapping(raw.get("aliases", {}), "values.aliases")
        aliases = []
        for column, mapping in aliases_raw.items():
            mapping = _mapping(mapping, f"values.aliases.{column}")
            aliases.append(
                (
                    _normalize_column(str(column)),
                    tuple((_normalize_cell(source), _normalize_cell(target)) for source, target in mapping.items()),
                )
            )
        return cls(
            numeric=NumericPolicy.from_raw(raw.get("numeric", {})),
            timestamps=timestamps,
            nulls=nulls,
            aliases=tuple(aliases),
        )


@dataclass(frozen=True)
class WindowBoundary:
    source: str
    target: str
    duration_ns: int

    @classmethod
    def from_raw(cls, raw: Any) -> "WindowBoundary":
        raw = _mapping(raw, "window_boundary")
        _reject_unknown(raw, {"from", "to", "duration"}, "window_boundary")
        source = str(raw.get("from", "")).strip().lower()
        target = str(raw.get("to", "")).strip().lower()
        if source not in {"start", "end"} or target not in {"start", "end"} or source == target:
            raise ValueError("window_boundary requires distinct start/end roles")
        duration_ns = _parse_fixed_duration_ns(raw.get("duration"))
        return cls(source=source, target=target, duration_ns=duration_ns)


@dataclass(frozen=True)
class ReshapeKey:
    column: str
    output: str
    window_boundary: WindowBoundary | None = None

    @classmethod
    def from_raw(cls, raw: Any) -> "ReshapeKey":
        if isinstance(raw, str):
            column = _normalize_column(raw)
            return cls(column=column, output=column)
        raw = _mapping(raw, "reshape.row_keys entry")
        _reject_unknown(raw, {"column", "output", "window_boundary"}, "reshape.row_keys entry")
        column = raw.get("column")
        if not column:
            raise ValueError("reshape.row_keys entry requires column")
        return cls(
            column=_normalize_column(str(column)),
            output=_normalize_column(str(raw.get("output") or column)),
            window_boundary=(
                WindowBoundary.from_raw(raw["window_boundary"])
                if raw.get("window_boundary") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class LongToWideRule:
    row_keys: tuple[ReshapeKey, ...]
    field_column: str
    value_column: str
    fields: tuple[tuple[str, str], ...]

    @classmethod
    def from_raw(cls, raw: Any) -> "LongToWideRule":
        raw = _mapping(raw, "normalization.reshape entry")
        _reject_unknown(
            raw,
            {"type", "row_keys", "field_column", "value_column", "fields"},
            "normalization.reshape entry",
        )
        if str(raw.get("type", "")).strip().lower() != "long_to_wide":
            raise ValueError("only long_to_wide reshape is supported")
        row_keys_raw = raw.get("row_keys", ())
        if not isinstance(row_keys_raw, (list, tuple)):
            raise ValueError("reshape.row_keys must be a list")
        field_column = raw.get("field_column")
        value_column = raw.get("value_column")
        if not field_column or not value_column:
            raise ValueError("long_to_wide requires field_column and value_column")
        fields_raw = _mapping(raw.get("fields"), "reshape.fields")
        if not fields_raw:
            raise ValueError("long_to_wide requires non-empty fields")
        row_keys = tuple(ReshapeKey.from_raw(value) for value in row_keys_raw)
        fields = tuple(
            (_normalize_cell(source), _normalize_column(str(target)))
            for source, target in fields_raw.items()
        )
        output_columns = [key.output for key in row_keys] + [target for _, target in fields]
        if len(output_columns) != len(set(output_columns)):
            raise ValueError("long_to_wide output column names must be unique")
        return cls(
            row_keys=row_keys,
            field_column=_normalize_column(str(field_column)),
            value_column=_normalize_column(str(value_column)),
            fields=fields,
        )


@dataclass(frozen=True)
class NormalizationPolicy:
    reshape: tuple[LongToWideRule, ...] = ()
    pivot: Any = None

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizationPolicy":
        raw = _mapping(raw, "normalization")
        _reject_unknown(raw, {"reshape", "pivot"}, "normalization")
        reshape_raw = raw.get("reshape", ())
        if isinstance(reshape_raw, dict):
            reshape_raw = (reshape_raw,)
        if not isinstance(reshape_raw, (list, tuple)):
            raise ValueError("normalization.reshape must be an object or list")
        from .tabular_reshape import TabularRule
        from .selected_pivot import PivotRule
        from .pivot_equivalence import parse_binding_hint
        if raw.get("pivot") is not None and not isinstance(raw.get("pivot"), bool) and reshape_raw:
            raise ValueError("pivot and legacy reshape cannot be combined; preserve key/window roles when migrating")
        return cls(pivot=(True if raw.get("pivot") is True else None) if isinstance(raw.get("pivot"), bool) else (PivotRule.from_raw(raw["pivot"]) if raw.get("pivot") is not None else None), reshape=tuple(
            parse_binding_hint(value) if raw.get("pivot") is True else TabularRule.from_raw(value) if isinstance(value, dict) and value.get("type") == "tabular"
            else LongToWideRule.from_raw(value) for value in reshape_raw
        ))


@dataclass(frozen=True)
class MatchPolicy:
    profile: str = "relational"
    columns: ColumnPolicy = ColumnPolicy()
    rows: RowPolicy = RowPolicy()
    values: ValuePolicy = ValuePolicy()
    normalization: NormalizationPolicy = NormalizationPolicy()

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "MatchPolicy":
        raw = _mapping(raw or {}, "match_policy")
        _reject_unknown(raw, {"profile", "columns", "rows", "values", "normalization"}, "match_policy")
        profile = str(raw.get("profile", "relational")).strip().lower()
        if profile not in {"relational", "prometheus", "flux", "influxql", "iotdb", "dolphindb"}:
            raise ValueError(f"unsupported match_policy.profile: {profile!r}")
        return cls(
            profile=profile,
            columns=ColumnPolicy.from_raw(raw.get("columns", {})),
            rows=RowPolicy.from_raw(raw.get("rows", {})),
            values=ValuePolicy.from_raw(raw.get("values", {})),
            normalization=NormalizationPolicy.from_raw(raw.get("normalization", {})),
        )


def normalize_output(stdout: str, profile: str = "relational") -> NormalizedResult:
    resource_guard.check_text(stdout)
    text = _clean_text(stdout)
    if profile == "dolphindb":
        scalar = _try_dolphindb_scalar(text)
        if scalar is not None:
            return _normalize_temporal_result(scalar)
    result = _try_json(text, profile)
    if result is None:
        result = _try_delimited(text)
    if result is None:
        result = _try_single_column_table(text)
    if result is None:
        result = NormalizedResult(columns=(), rows=(), text=text, structured=False)
    result = _apply_result_profile(result, profile)
    return _normalize_temporal_result(result)


def compare_outputs(
    expected_stdout: str,
    actual_stdout: str,
    policy: MatchPolicy | None = None,
) -> tuple[bool, str]:
    if resource_guard.enabled() and not resource_guard.in_worker():
        resource_guard.check_text(expected_stdout)
        resource_guard.check_text(actual_stdout)
        try:
            return tuple(resource_guard.isolated("compare", {
                "gold": expected_stdout, "generated": actual_stdout,
                "policy": resource_guard.pack_policy(policy)},
                resource_guard.setting("TSDB_COMPARE_SECONDS", 180)))
        except TimeoutError as exc:
            raise resource_guard.ResourceLimitExceeded(str(exc)) from exc
    policy = policy or MatchPolicy.from_dict({})
    token = _PRESERVE_IDENTITY_TEXT.set(policy.normalization.pivot is True)
    try:
        expected = normalize_output(expected_stdout, policy.profile)
        actual = normalize_output(actual_stdout, policy.profile)
    finally:
        _PRESERVE_IDENTITY_TEXT.reset(token)
    if not expected.structured or not actual.structured:
        if expected.text == actual.text:
            return True, "text output matches"
        return False, "text output differs"

    # JSON object keys and some native profiles retain their original spelling,
    # while policy column references and delimited headers are normalized. Do
    # this after decoding so values are still read through the original keys.
    canonical = []
    for side, result in (("gold", expected), ("prediction", actual)):
        columns = tuple(_normalize_column(column) for column in result.columns)
        if len(set(columns)) < len(set(result.columns)):
            return False, f"{side} column names collide after normalization"
        canonical.append(NormalizedResult(columns, result.rows, result.text, True))
    expected, actual = canonical

    from .tabular_reshape import TabularRule, apply_tabular, resolve_single_value_alias
    # Structural aliases are needed before detecting long input signatures.
    expected = _apply_column_aliases(expected, policy.columns.aliases)
    actual = _apply_column_aliases(actual, policy.columns.aliases)
    expected = _apply_value_aliases(expected, policy.values.aliases)
    actual = _apply_value_aliases(actual, policy.values.aliases)
    if policy.normalization.pivot is True:
        from .pivot_equivalence import compare_auto, projection_inputs, project_long_prediction
        decision = compare_auto(expected, actual, policy)
        if decision is not None and not decision[0] and policy.columns.mode == "gold_subset":
            if any(len(t.columns) != len(set(t.columns)) for t in (expected, actual)):
                return decision
            expected, actual, contracts, structural = projection_inputs(expected, actual, policy)
            retry = project_long_prediction(expected, actual, policy, contracts, structural)
            if retry is not None:
                if retry[0]:
                    return True, "pivot identity facts match (gold_subset long projection)"
                return retry
        # gold_subset must also hold on the identity-preserving pivot path.
        # Retry only a named, lossless projection: retain every reference
        # column, every prediction row and all cell values. Never guess field
        # identity from numerical similarity or weaken the pivot contract.
        if (
            decision is not None and not decision[0]
            and policy.columns.mode == "gold_subset"
            and expected.columns
            and len(set(expected.columns)) == len(expected.columns)
            and len(set(actual.columns)) == len(actual.columns)
            and len(expected.rows) == len(actual.rows)
            and len(expected.columns) <= len(actual.columns)
        ):
            mappings = []
            if set(expected.columns) <= set(actual.columns):
                mappings.append(tuple(actual.columns.index(col) for col in expected.columns))
            # Existing canonical names are semantic identities, not aliases.
            # Do not exchange two known metrics/keys because values happen to
            # be close. Unknown headers may be query aliases when names=ignore.
            common = set(expected.columns) & set(actual.columns)
            known = set(expected.columns) | structural
            for contract in contracts:
                known.update(contract.mapping)
            if policy.columns.names == "ignore":
                from itertools import chain
                mappings = chain(mappings, _column_mappings(expected, actual, policy, common))
            for indexes in mappings:
                if any(actual.columns[j] in known and actual.columns[j] != expected.columns[i]
                       for i, j in enumerate(indexes)):
                    continue
                projected = NormalizedResult(
                    expected.columns,
                    tuple(tuple(row[index] for index in indexes) for row in actual.rows),
                    actual.text, True,
                )
                projected_decision = compare_auto(expected, projected, policy)
                if projected_decision is not None and projected_decision[0]:
                    kind = "named projection" if all(expected.columns[i] == actual.columns[j] for i, j in enumerate(indexes)) else "alias projection"
                    return True, f"pivot identity facts match (gold_subset {kind})"
        if decision is not None:
            return decision
    elif policy.normalization.pivot is not None:
        from .selected_pivot import compare_selected
        return compare_selected(expected, actual, policy.normalization.pivot, policy)
    protected_columns = set()
    for rule in policy.normalization.reshape:
        before_expected, before_actual = expected, actual
        if isinstance(rule, TabularRule) and policy.columns.names == "ignore":
            resolved_expected = resolve_single_value_alias(expected, rule)
            resolved_actual = resolve_single_value_alias(actual, rule)
            if resolved_expected is not expected or resolved_actual is not actual:
                # These names encode field identities after pivoting, not mere
                # query aliases. Do not permute stocks/metrics to fit values.
                protected_columns.update(key.output for key in rule.row_keys)
                protected_columns.update(template.replace("{field}", field)
                                         for _, field in rule.fields
                                         for _, template in rule.value_columns)
            expected, actual = resolved_expected, resolved_actual
        reshape = apply_tabular if isinstance(rule, TabularRule) else _apply_long_to_wide
        expected, error = reshape(expected, rule)
        if error:
            return False, f"gold {error}"
        actual, error = reshape(actual, rule)
        if error:
            return False, f"prediction {error}"
        # When a reshape creates a named metric, a matching explicit name on
        # the other side is an identity. Do not exchange two declared fields.
        if expected is not before_expected or actual is not before_actual:
            identities = {key.output for key in rule.row_keys}
            if isinstance(rule, TabularRule):
                identities.update(template.replace("{field}", field)
                                  for _, field in rule.fields for _, template in rule.value_columns)
            else:
                identities.update(field for _, field in rule.fields)
            protected_columns.update(identities.intersection(expected.columns, actual.columns))

    expected = _drop_columns(expected, policy.columns.exclude)
    actual = _drop_columns(actual, policy.columns.exclude)

    if len(expected.rows) != len(actual.rows):
        return False, f"row count differs: expected {len(expected.rows)}, got {len(actual.rows)}"
    if policy.columns.mode == "exact" and len(expected.columns) != len(actual.columns):
        return False, f"column count differs: expected {len(expected.columns)}, got {len(actual.columns)}"
    if policy.columns.mode == "gold_subset" and len(expected.columns) > len(actual.columns):
        return False, f"column count differs: expected at least {len(expected.columns)}, got {len(actual.columns)}"

    # A same-name mapping is a valid first candidate under both column-name
    # policies. Checking it first avoids quadratic candidate construction for
    # large identical mock-gold outputs. All normalization, exclusions, row
    # ordering, partitioning and value tolerances still use the same policy.
    if expected.columns == actual.columns:
        matched, detail = _compare_rows(expected.columns, expected.rows, actual.rows, policy)
        if matched:
            return True, "focused columns and row tuples match (identity mapping)"

    mapping_found = False
    last_detail = "row values differ"
    for mapping in _column_mappings(expected, actual, policy, protected_columns):
        mapping_found = True
        projected = tuple(tuple(row[index] for index in mapping) for row in actual.rows)
        matched, detail = _compare_rows(expected.columns, expected.rows, projected, policy)
        if matched:
            rendered = ", ".join(
                f"{expected.columns[index]}->{actual.columns[prediction_index]}"
                for index, prediction_index in enumerate(mapping)
            )
            return True, f"focused columns and row tuples match ({rendered})"
        last_detail = detail
    if not mapping_found:
        return False, "no injective prediction-column mapping satisfies the focused gold columns"
    return False, last_detail


def _column_mappings(
    expected: NormalizedResult,
    actual: NormalizedResult,
    policy: MatchPolicy,
    protected_columns: set[str] | frozenset[str] = frozenset(),
) -> Iterator[tuple[int, ...]]:
    expected_count = len(expected.columns)
    actual_count = len(actual.columns)
    if expected_count == 0:
        yield ()
        return

    candidates: list[list[int]] = []
    for expected_index, expected_column in enumerate(expected.columns):
        possible = []
        for actual_index, actual_column in enumerate(actual.columns):
            if (policy.columns.names == "strict" or expected_column in protected_columns) and expected_column != actual_column:
                continue
            if _column_may_match(
                expected_column,
                tuple(row[expected_index] for row in expected.rows),
                tuple(row[actual_index] for row in actual.rows),
                policy,
            ):
                possible.append(actual_index)
        if not possible:
            return
        candidates.append(possible)

    order = sorted(range(expected_count), key=lambda index: len(candidates[index]))
    assigned = [-1] * expected_count
    used: set[int] = set()
    def visit(depth: int) -> Iterator[tuple[int, ...]]:
        if depth == len(order):
            if policy.columns.mode == "exact" and len(used) != actual_count:
                return
            yield tuple(assigned)
            return
        expected_index = order[depth]
        for actual_index in candidates[expected_index]:
            if actual_index in used:
                continue
            assigned[expected_index] = actual_index
            used.add(actual_index)
            yield from visit(depth + 1)
            used.remove(actual_index)
            assigned[expected_index] = -1

    yield from visit(0)


def _column_may_match(
    column: str,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
    policy: MatchPolicy,
) -> bool:
    if len(expected) != len(actual):
        return False
    if policy.rows.mode == "ordered" or (policy.rows.mode == "sorted" and policy.rows.ties == "strict"):
        return all(_cells_equal(left, right, column, policy.values) for left, right in zip(expected, actual))
    temporal_context = any(
        isinstance(value, _TemporalCell)
        for values in (expected, actual)
        for value in values
    )
    if temporal_context:
        if _contextual_cell_multiset(expected, True) == _contextual_cell_multiset(actual, True):
            return True
        if not _mixed_numeric_tolerance(column, expected, actual, policy.values):
            return False
    if expected == actual or _exact_cell_multiset(expected) == _exact_cell_multiset(actual):
        return True
    if _column_comparison_is_exact(column, expected, actual, policy.values):
        return False

    def predicate(left: str, right: str) -> bool:
        return _cells_equal(left, right, column, policy.values)

    # A successful sorted pairing proves a match.  Failure is not conclusive
    # under tolerance, so the graph matcher remains the semantic fallback.
    if _numeric_sequences_match_in_sorted_order(expected, actual, predicate):
        return True
    return _sequences_match_unordered(expected, actual, predicate)


def _compare_rows(
    columns: tuple[str, ...],
    expected: tuple[tuple[str, ...], ...],
    actual: tuple[tuple[str, ...], ...],
    policy: MatchPolicy,
) -> tuple[bool, str]:
    if policy.rows.mode == "ordered":
        return (
            (True, "ordered rows match")
            if _rows_match_ordered(columns, expected, actual, policy.values)
            else (False, "ordered row values differ")
        )
    if policy.rows.mode == "unordered":
        return (
            (True, "unordered row tuples match")
            if _rows_match_unordered(columns, expected, actual, policy.values)
            else (False, "unordered row tuples differ")
        )
    if policy.rows.mode == "sorted":
        expected_order, error = _resolve_order_indexes(columns, policy.rows.order_by)
        if error:
            return False, error
        if not _is_sorted(expected, expected_order) or not _is_sorted(actual, expected_order):
            return False, "rows violate the declared sort order"
        if policy.rows.ties == "strict":
            matched = _rows_match_ordered(columns, expected, actual, policy.values)
        else:
            matched = _rows_match_unordered(columns, expected, actual, policy.values)
        return (matched, "sorted rows match" if matched else "sorted row values differ")

    partition_indexes = _indexes_for_names(columns, policy.rows.partition_by)
    if partition_indexes is None:
        return False, "missing rows.partition_by column"
    order_indexes, error = _resolve_order_indexes(columns, policy.rows.order_by)
    if error:
        return False, error
    temporal_partition_indexes = frozenset(
        index
        for index in partition_indexes
        if any(
            isinstance(row[index], _TemporalCell)
            for rows in (expected, actual)
            for row in rows
        )
    )
    expected_groups = _partition_rows(expected, partition_indexes, temporal_partition_indexes)
    actual_groups = _partition_rows(actual, partition_indexes, temporal_partition_indexes)
    if set(expected_groups) != set(actual_groups):
        return False, "partition key values differ"
    for key, expected_rows in expected_groups.items():
        actual_rows = actual_groups[key]
        if not _is_sorted(expected_rows, order_indexes) or not _is_sorted(actual_rows, order_indexes):
            return False, f"partition {key!r} violates the declared sort order"
        if policy.rows.ties == "strict":
            matched = _rows_match_ordered(columns, expected_rows, actual_rows, policy.values)
        else:
            matched = _rows_match_unordered(columns, expected_rows, actual_rows, policy.values)
        if not matched:
            return False, f"partition {key!r} row values differ"
    return True, "partitioned row sequences match"


def _rows_match_ordered(
    columns: tuple[str, ...],
    expected: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    actual: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    values: ValuePolicy,
) -> bool:
    return len(expected) == len(actual) and all(
        _row_equal(columns, left, right, values) for left, right in zip(expected, actual)
    )


def _rows_match_unordered(
    columns: tuple[str, ...],
    expected: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    actual: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    values: ValuePolicy,
) -> bool:
    if len(expected) != len(actual):
        return False
    if all(left == right for left, right in zip(expected, actual)):
        return True
    if _exact_row_multiset(expected) == _exact_row_multiset(actual):
        return True

    temporal_indexes = frozenset(
        index
        for index in range(len(columns))
        if any(
            isinstance(row[index], _TemporalCell)
            for rows in (expected, actual)
            for row in rows
        )
    )
    exact_indexes = _exact_comparison_indexes(columns, expected, actual, values)
    if not exact_indexes:
        return _row_groups_match(columns, expected, actual, values)

    # Rows cannot match across values from exact-comparison columns.  Splitting
    # on those values keeps each remaining tolerance graph as small as possible.
    expected_groups = _partition_rows_by_exact_values(expected, exact_indexes, temporal_indexes)
    actual_groups = _partition_rows_by_exact_values(actual, exact_indexes, temporal_indexes)
    if set(expected_groups) != set(actual_groups):
        return False
    return all(
        _row_groups_match(columns, expected_rows, actual_groups[key], values)
        for key, expected_rows in expected_groups.items()
    )


def _row_groups_match(
    columns: tuple[str, ...],
    expected: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    actual: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    values: ValuePolicy,
) -> bool:
    if len(expected) != len(actual):
        return False
    if _exact_row_multiset(expected) == _exact_row_multiset(actual):
        return True
    # Lexicographic pairing is only a positive fast path: multidimensional
    # tolerance can require a crossed assignment that sorting does not find.
    expected_sorted = sorted(expected, key=_exact_row_key)
    actual_sorted = sorted(actual, key=_exact_row_key)
    if _rows_match_ordered(columns, expected_sorted, actual_sorted, values):
        return True
    return _perfect_bipartite_match(
        len(expected),
        len(actual),
        lambda left, right: _row_equal(columns, expected[left], actual[right], values),
    )


def _mixed_numeric_tolerance(column, expected, actual, values):
    # A timestamp somewhere in a column does not make unrelated numeric pairs
    # exact. Only the pairs involving timestamps require temporal comparison.
    tolerance = values.numeric.for_column(column)
    return (tolerance.absolute != 0 or tolerance.relative != 0) and all(
        any(not isinstance(v, _TemporalCell) and _finite_decimal(v) is not None
            for v in sequence)
        for sequence in (expected, actual)
    )


def _exact_comparison_indexes(
    columns: tuple[str, ...],
    expected: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    actual: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    values: ValuePolicy,
) -> tuple[int, ...]:
    indexes: list[int] = []
    for index, column in enumerate(columns):
        if any(
            isinstance(row[index], _TemporalCell)
            for rows in (expected, actual)
            for row in rows
        ):
            if not _mixed_numeric_tolerance(column, (row[index] for row in expected),
                                            (row[index] for row in actual), values):
                indexes.append(index)
            continue
        tolerance = values.numeric.for_column(column)
        if tolerance.absolute == 0 and tolerance.relative == 0:
            indexes.append(index)
            continue
        if all(
            _finite_decimal(row[index]) is None
            for rows in (expected, actual)
            for row in rows
        ):
            indexes.append(index)
    return tuple(indexes)


def _partition_rows_by_exact_values(
    rows: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    indexes: tuple[int, ...],
    temporal_indexes: frozenset[int] = frozenset(),
) -> dict[tuple[tuple[str, str | Decimal], ...], list[tuple[str, ...]]]:
    output: dict[
        tuple[tuple[str, str | Decimal], ...], list[tuple[str, ...]]
    ] = {}
    for row in rows:
        key = tuple(
            _contextual_cell_key(row[index], index in temporal_indexes)
            for index in indexes
        )
        output.setdefault(key, []).append(row)
    return output


def _exact_row_multiset(
    rows: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
) -> Counter[tuple[tuple[str, str | Decimal], ...]]:
    return Counter(_exact_row_key(row) for row in rows)


def _exact_row_key(row: tuple[str, ...]) -> tuple[tuple[str, str | Decimal], ...]:
    return tuple(_exact_cell_key(cell) for cell in row)


def _row_equal(columns: tuple[str, ...], left: tuple[str, ...], right: tuple[str, ...], values: ValuePolicy) -> bool:
    return len(left) == len(right) and all(
        _cells_equal(left_cell, right_cell, column, values)
        for column, left_cell, right_cell in zip(columns, left, right)
    )


def _sequences_match_unordered(
    expected: tuple[str, ...],
    actual: tuple[str, ...],
    predicate: Callable[[str, str], bool],
) -> bool:
    return _perfect_bipartite_match(
        len(expected), len(actual), lambda left, right: predicate(expected[left], actual[right])
    )


def _perfect_bipartite_match(left_size: int, right_size: int, predicate: Callable[[int, int], bool]) -> bool:
    if left_size != right_size:
        return False
    right_match = [-1] * right_size
    for start_left in range(left_size):
        parent_left = {start_left: -1}
        parent_right: dict[int, int] = {}
        queue = deque([start_left])
        free_right = -1

        while queue and free_right == -1:
            left = queue.popleft()
            for right in range(right_size):
                if right in parent_right or not predicate(left, right):
                    continue
                parent_right[right] = left
                matched_left = right_match[right]
                if matched_left == -1:
                    free_right = right
                    break
                if matched_left not in parent_left:
                    parent_left[matched_left] = right
                    queue.append(matched_left)

        if free_right == -1:
            return False

        right = free_right
        while right != -1:
            left = parent_right[right]
            previous_right = parent_left[left]
            right_match[right] = left
            right = previous_right

    return True


def _exact_cell_multiset(values: tuple[str, ...]) -> Counter[tuple[str, str | Decimal]]:
    return Counter(_exact_cell_key(value) for value in values)


def _contextual_cell_multiset(
    values: tuple[str, ...], temporal_context: bool
) -> Counter[tuple[str, str | Decimal]]:
    return Counter(_contextual_cell_key(value, temporal_context) for value in values)


def _numeric_sequences_match_in_sorted_order(
    expected: tuple[str, ...],
    actual: tuple[str, ...],
    predicate: Callable[[str, str], bool],
) -> bool:
    expected_numbers: list[tuple[Decimal, str]] = []
    actual_numbers: list[tuple[Decimal, str]] = []
    expected_exact: Counter[tuple[str, str | Decimal]] = Counter()
    actual_exact: Counter[tuple[str, str | Decimal]] = Counter()
    for value in expected:
        number = _finite_decimal(value)
        if number is None:
            expected_exact[_exact_cell_key(value)] += 1
        else:
            expected_numbers.append((number, value))
    for value in actual:
        number = _finite_decimal(value)
        if number is None:
            actual_exact[_exact_cell_key(value)] += 1
        else:
            actual_numbers.append((number, value))
    if expected_exact != actual_exact or len(expected_numbers) != len(actual_numbers):
        return False
    expected_numbers.sort(key=lambda item: item[0])
    actual_numbers.sort(key=lambda item: item[0])
    return all(
        predicate(expected_value, actual_value)
        for (_, expected_value), (_, actual_value) in zip(expected_numbers, actual_numbers)
    )


def _exact_cell_key(value: str) -> tuple[str, str | Decimal]:
    if value in {NULL_CELL, MISSING_CELL}:
        return "sentinel", value
    if isinstance(value, _TemporalCell):
        return "temporal", Decimal(value.epoch_ns)
    number = _finite_decimal(value)
    if number is not None:
        return "number", number
    return "text", value


def _contextual_cell_key(value: str, temporal_context: bool) -> tuple[str, str | Decimal]:
    if temporal_context:
        timestamp = _comparison_timestamp_ns(value)
        if timestamp is not None:
            return "temporal", Decimal(timestamp)
    return _exact_cell_key(value)


def _column_comparison_is_exact(
    column: str,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
    values: ValuePolicy,
) -> bool:
    if any(
        isinstance(value, _TemporalCell)
        for sequence in (expected, actual)
        for value in sequence
    ):
        return False
    tolerance = values.numeric.for_column(column)
    if tolerance.absolute == 0 and tolerance.relative == 0:
        return True
    return all(
        _finite_decimal(value) is None
        for sequence in (expected, actual)
        for value in sequence
    )


def _cells_equal(left: str, right: str, column: str, policy: ValuePolicy) -> bool:
    if left == right:
        return True
    if left in {NULL_CELL, MISSING_CELL} or right in {NULL_CELL, MISSING_CELL}:
        return False
    if isinstance(left, _TemporalCell) or isinstance(right, _TemporalCell):
        left_timestamp = _comparison_timestamp_ns(left)
        right_timestamp = _comparison_timestamp_ns(right)
        return (
            left_timestamp is not None
            and right_timestamp is not None
            and left_timestamp == right_timestamp
        )
    left_number = _finite_decimal(left)
    right_number = _finite_decimal(right)
    if left_number is None or right_number is None:
        return False
    tolerance = policy.numeric.for_column(column)
    delta = abs(left_number - right_number)
    scale = max(abs(left_number), abs(right_number))
    return delta <= max(tolerance.absolute, tolerance.relative * scale)


def _finite_decimal(value: str) -> Decimal | None:
    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _resolve_order_indexes(
    columns: tuple[str, ...], order_by: tuple[OrderBy, ...]
) -> tuple[list[tuple[int, OrderBy]], str]:
    output: list[tuple[int, OrderBy]] = []
    for item in order_by:
        try:
            output.append((columns.index(item.column), item))
        except ValueError:
            return [], f"missing rows.order_by column: {item.column}"
    return output, ""


def _is_sorted(
    rows: Iterable[tuple[str, ...]], order_indexes: list[tuple[int, OrderBy]]
) -> bool:
    rows = list(rows)
    return all(_compare_order_key(left, right, order_indexes) <= 0 for left, right in zip(rows, rows[1:]))


def _compare_order_key(
    left: tuple[str, ...], right: tuple[str, ...], order_indexes: list[tuple[int, OrderBy]]
) -> int:
    for index, item in order_indexes:
        left_cell = left[index]
        right_cell = right[index]
        comparison = _compare_order_cell(left_cell, right_cell, item.nulls)
        if comparison:
            involves_null = left_cell in {NULL_CELL, MISSING_CELL} or right_cell in {
                NULL_CELL,
                MISSING_CELL,
            }
            return -comparison if item.direction == "desc" and not involves_null else comparison
    return 0


def _compare_order_cell(left: str, right: str, nulls: str) -> int:
    left_null = left in {NULL_CELL, MISSING_CELL}
    right_null = right in {NULL_CELL, MISSING_CELL}
    if left_null or right_null:
        if left_null and right_null:
            return 0
        return (-1 if left_null else 1) if nulls == "first" else (1 if left_null else -1)
    if isinstance(left, _TemporalCell) or isinstance(right, _TemporalCell):
        left_timestamp = _comparison_timestamp_ns(left)
        right_timestamp = _comparison_timestamp_ns(right)
        if left_timestamp is not None and right_timestamp is not None:
            if left_timestamp < right_timestamp:
                return -1
            if left_timestamp > right_timestamp:
                return 1
            return 0
    left_number = _finite_decimal(left)
    right_number = _finite_decimal(right)
    left_value: Decimal | str = left_number if left_number is not None and right_number is not None else left
    right_value: Decimal | str = right_number if left_number is not None and right_number is not None else right
    if left_value < right_value:
        return -1
    if left_value > right_value:
        return 1
    return 0


def _partition_rows(
    rows: tuple[tuple[str, ...], ...],
    indexes: tuple[int, ...],
    temporal_indexes: frozenset[int] = frozenset(),
) -> dict[tuple[object, ...], list[tuple[str, ...]]]:
    output: dict[tuple[object, ...], list[tuple[str, ...]]] = {}
    for row in rows:
        key = []
        for index in indexes:
            value = row[index]
            timestamp = _comparison_timestamp_ns(value) if index in temporal_indexes else None
            key.append(("temporal", timestamp) if timestamp is not None else ("value", value))
        output.setdefault(tuple(key), []).append(row)
    return output


def _indexes_for_names(columns: tuple[str, ...], names: tuple[str, ...]) -> tuple[int, ...] | None:
    indexes = []
    for name in names:
        try:
            indexes.append(columns.index(name))
        except ValueError:
            return None
    return tuple(indexes)


def _apply_long_to_wide(result: NormalizedResult, rule: LongToWideRule) -> tuple[NormalizedResult, str]:
    required = [key.column for key in rule.row_keys] + [rule.field_column, rule.value_column]
    if not all(column in result.columns for column in required):
        # Without the complete long-table signature, this side is already wide.
        # The normal matcher validates its shape and values, including aliases.
        return result, ""
    key_indexes = [result.columns.index(key.column) for key in rule.row_keys]
    field_index = result.columns.index(rule.field_column)
    value_index = result.columns.index(rule.value_column)
    fields = dict(rule.fields)
    rows_by_key: dict[tuple[str, ...], dict[str, str]] = {}
    for row in result.rows:
        output_column = fields.get(row[field_index])
        if output_column is None:
            continue
        key_values = []
        for key, index in zip(rule.row_keys, key_indexes):
            value = row[index]
            if key.window_boundary is not None:
                shifted = _convert_window_boundary(value, key.window_boundary)
                if shifted is None:
                    return result, f"window boundary value is not a recognized timestamp: {value!r}"
                value = shifted
            key_values.append(value)
        key_tuple = tuple(key_values)
        values = rows_by_key.setdefault(key_tuple, {})
        value = row[value_index]
        if output_column in values:
            return result, f"long_to_wide found duplicate values for {key_tuple!r}/{output_column!r}"
        values[output_column] = value
    if not rows_by_key:
        return result, "long_to_wide found no configured field values"
    output_columns = tuple(key.output for key in rule.row_keys) + tuple(fields.values())
    output_rows = tuple(
        key + tuple(values.get(column, MISSING_CELL) for column in output_columns[len(rule.row_keys) :])
        for key, values in rows_by_key.items()
    )
    if any(MISSING_CELL in row for row in output_rows):
        return result, "long_to_wide is missing one or more configured fields"
    return NormalizedResult(output_columns, output_rows, result.text, True), ""


def _convert_window_boundary(value: str, boundary: WindowBoundary) -> str | None:
    timestamp = _parse_contextual_timestamp_ns(value)
    if timestamp is None:
        timestamp = _comparison_timestamp_ns(value)
    if timestamp is None:
        return None
    if boundary.source == "end" and boundary.target == "start":
        timestamp -= boundary.duration_ns
    elif boundary.source == "start" and boundary.target == "end":
        timestamp += boundary.duration_ns
    else:  # guarded by policy validation
        return None
    return _TemporalCell(timestamp)


def _parse_fixed_duration_ns(raw: Any) -> int:
    if raw is None:
        raise ValueError("window_boundary.duration is required")
    text = str(raw).strip()
    iso = re.fullmatch(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", text, re.I)
    if iso:
        seconds = sum(
            Decimal(value or "0") * multiplier
            for value, multiplier in zip(iso.groups(), (Decimal(3600), Decimal(60), Decimal(1)))
        )
    else:
        match = re.fullmatch(r"(\d+(?:\.\d+)?)(ns|us|ms|s|m|h|d|w)", text, re.I)
        if not match:
            raise ValueError("window_boundary.duration must be a fixed duration such as 10m or PT10M")
        multipliers = {
            "ns": Decimal("0.000000001"),
            "us": Decimal("0.000001"),
            "ms": Decimal("0.001"),
            "s": Decimal(1),
            "m": Decimal(60),
            "h": Decimal(3600),
            "d": Decimal(86400),
            "w": Decimal(604800),
        }
        seconds = Decimal(match.group(1)) * multipliers[match.group(2).lower()]
    nanoseconds = seconds * Decimal(1_000_000_000)
    if nanoseconds <= 0 or nanoseconds != nanoseconds.to_integral_value():
        raise ValueError("window_boundary.duration must resolve to a positive whole number of nanoseconds")
    return int(nanoseconds)


def _apply_column_aliases(
    result: NormalizedResult, aliases: tuple[tuple[str, str], ...]
) -> NormalizedResult:
    if not aliases:
        return result
    mapping = dict(aliases)
    columns = tuple(mapping.get(column, column) for column in result.columns)
    return NormalizedResult(columns, result.rows, result.text, result.structured)


def _apply_value_aliases(
    result: NormalizedResult,
    aliases: tuple[tuple[str, tuple[tuple[str, str], ...]], ...],
) -> NormalizedResult:
    if not aliases:
        return result
    by_column = {column: dict(mapping) for column, mapping in aliases}
    rows = tuple(
        tuple(by_column.get(column, {}).get(value, value) for column, value in zip(result.columns, row))
        for row in result.rows
    )
    return NormalizedResult(result.columns, rows, result.text, result.structured)


def _drop_columns(result: NormalizedResult, names: tuple[str, ...]) -> NormalizedResult:
    if not names:
        return result
    excluded = set(names)
    indexes = [index for index, column in enumerate(result.columns) if column not in excluded]
    return NormalizedResult(
        tuple(result.columns[index] for index in indexes),
        tuple(tuple(row[index] for index in indexes) for row in result.rows),
        result.text,
        result.structured,
    )


def _apply_result_profile(result: NormalizedResult, profile: str) -> NormalizedResult:
    if not result.structured:
        return result
    if profile == "prometheus":
        # The benchmark uses the instant-query endpoint.  Its scalar/vector
        # sample timestamp is the evaluation timestamp chosen by the server,
        # so sequential gold/prediction executions legitimately differ.  A
        # matrix timestamp remains a semantic sample coordinate and is kept.
        result = _drop_columns(result, ("__evaluation_time__",))
    elif profile == "flux":
        result = _drop_columns(result, ("table",))
        if "result" in result.columns:
            index = result.columns.index("result")
            distinct = {row[index] for row in result.rows if row[index] not in {NULL_CELL, MISSING_CELL}}
            if len(distinct) <= 1:
                result = _drop_columns(result, ("result",))
            else:
                result = _apply_column_aliases(result, (("result", "__result__"),))
    elif profile == "influxql":
        for column in ("__statement__", "__measurement__"):
            if column not in result.columns:
                continue
            index = result.columns.index(column)
            distinct = {row[index] for row in result.rows}
            if len(distinct) <= 1:
                result = _drop_columns(result, (column,))
    elif profile == "iotdb":
        result = _canonicalize_iotdb_alignment(result)
    return result


def _canonicalize_iotdb_alignment(result: NormalizedResult) -> NormalizedResult:
    time_indexes = [index for index, column in enumerate(result.columns) if column == "time"]
    if not time_indexes:
        return result
    if "device" in result.columns and len(time_indexes) == 1:
        time_index = time_indexes[0]
        device_index = result.columns.index("device")
        measurement_indexes = [
            index for index in range(len(result.columns)) if index not in {time_index, device_index}
        ]
        rows = []
        for row in result.rows:
            for index in measurement_indexes:
                if row[index] in {NULL_CELL, MISSING_CELL}:
                    continue
                path = f"{row[device_index]}.{result.columns[index]}"
                rows.append((row[time_index], path, row[index]))
        return NormalizedResult(("time", "path", "value"), tuple(rows), result.text, True)
    if len(time_indexes) == 1:
        time_index = time_indexes[0]
        path_indexes = [
            index for index, column in enumerate(result.columns) if index != time_index and column.startswith("root.")
        ]
        if not path_indexes:
            return result
        rows = []
        for row in result.rows:
            for index in path_indexes:
                if row[index] in {NULL_CELL, MISSING_CELL}:
                    continue
                rows.append((row[time_index], result.columns[index], row[index]))
        return NormalizedResult(("time", "path", "value"), tuple(rows), result.text, True)
    # DISABLE ALIGN emits one time/value pair per series.  Repeated Time
    # headers are preserved by the generic table parser.
    pairs = []
    for index in time_indexes:
        if index + 1 < len(result.columns) and result.columns[index + 1].startswith("root."):
            pairs.append((index, index + 1))
    if not pairs:
        return result
    rows = []
    for row in result.rows:
        for time_index, value_index in pairs:
            if row[time_index] in {NULL_CELL, MISSING_CELL} or row[value_index] in {NULL_CELL, MISSING_CELL}:
                continue
            rows.append((row[time_index], result.columns[value_index], row[value_index]))
    return NormalizedResult(("time", "path", "value"), tuple(rows), result.text, True)


def _try_json(text: str, profile: str) -> NormalizedResult | None:
    if not text or text[0] not in "[{":
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    questdb = _questdb_json_result(data, text)
    if questdb is not None:
        return questdb
    if profile == "influxql":
        influxql = _influxql_json_result(data, text)
        if influxql is not None:
            return influxql
    if profile == "dolphindb":
        dolphin = _dolphindb_json_result(data, text)
        if dolphin is not None:
            return dolphin
    rows = _json_rows(data)
    if rows is None:
        return None
    return _dict_rows_result(rows, text)


def _questdb_json_result(data: Any, text: str) -> NormalizedResult | None:
    if not isinstance(data, dict) or not isinstance(data.get("columns"), list) or not isinstance(data.get("dataset"), list):
        return None
    columns = []
    for column in data["columns"]:
        if not isinstance(column, dict) or "name" not in column:
            return None
        columns.append(_normalize_column(str(column["name"])))
    rows = []
    for row in data["dataset"]:
        if not isinstance(row, list) or len(row) != len(columns):
            return None
        rows.append(tuple(_normalize_cell(value) for value in row))
    return NormalizedResult(tuple(columns), tuple(rows), text, True)


def _influxql_json_result(data: Any, text: str) -> NormalizedResult | None:
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        return None
    rows: list[dict[str, Any]] = []
    for statement_index, result in enumerate(data["results"]):
        if not isinstance(result, dict):
            return None
        for series in result.get("series", []):
            if not isinstance(series, dict):
                return None
            columns = series.get("columns")
            values = series.get("values")
            tags = series.get("tags", {})
            if not isinstance(columns, list) or not isinstance(values, list) or not isinstance(tags, dict):
                return None
            for value_row in values:
                if not isinstance(value_row, list) or len(value_row) != len(columns):
                    return None
                row = {
                    "__statement__": statement_index,
                    "__measurement__": series.get("name", ""),
                    **{str(key): value for key, value in tags.items()},
                    **{str(column): value for column, value in zip(columns, value_row)},
                }
                rows.append(row)
    return _dict_rows_result(rows, text)


def _dolphindb_json_result(data: Any, text: str) -> NormalizedResult | None:
    if isinstance(data, dict) and {"rowLabels", "columnLabels", "data"} <= set(data):
        row_labels = data["rowLabels"]
        column_labels = data["columnLabels"]
        matrix = data["data"]
        if not isinstance(row_labels, list) or not isinstance(column_labels, list) or not isinstance(matrix, list):
            return None
        if len(row_labels) != len(matrix):
            return None
        rows = []
        for label, values in zip(row_labels, matrix):
            if not isinstance(values, list) or len(values) != len(column_labels):
                return None
            rows.append((_normalize_cell(label), *(_normalize_cell(value) for value in values)))
        return NormalizedResult(
            ("row_key", *(_normalize_column(str(value)) for value in column_labels)),
            tuple(rows),
            text,
            True,
        )
    if isinstance(data, list) and all(not isinstance(value, (dict, list)) for value in data):
        return NormalizedResult(("value",), tuple((_normalize_cell(value),) for value in data), text, True)
    if isinstance(data, list) and all(isinstance(value, list) for value in data):
        width = len(data[0]) if data else 0
        if any(len(value) != width for value in data):
            return None
        return NormalizedResult(
            tuple(f"column_{index}" for index in range(width)),
            tuple(tuple(_normalize_cell(cell) for cell in row) for row in data),
            text,
            True,
        )
    return None


def _try_dolphindb_scalar(text: str) -> NormalizedResult | None:
    if not text or text[0] in "[{" or "\n" in text:
        return None
    value = _normalize_cell(text)
    if (
        _finite_decimal(value) is None
        and _parse_contextual_timestamp_ns(value) is None
        and value not in {"NaN", "Infinity", "-Infinity"}
    ):
        return None
    return NormalizedResult(("value",), ((value,),), text, True)


def _json_rows(data: Any) -> list[dict[str, Any]] | None:
    if isinstance(data, list) and all(isinstance(row, dict) for row in data):
        return data
    if isinstance(data, dict):
        prometheus = _prometheus_json_rows(data)
        if prometheus is not None:
            return prometheus
        for key in ("rows", "data"):
            value = data.get(key)
            if isinstance(value, list) and all(isinstance(row, dict) for row in value):
                return value
    return None


def _prometheus_json_rows(data: dict[str, Any]) -> list[dict[str, Any]] | None:
    payload = data.get("data")
    if data.get("status") != "success" or not isinstance(payload, dict):
        return None
    result_type = payload.get("resultType")
    result = payload.get("result")
    if result_type in {"scalar", "string"} and isinstance(result, list) and len(result) == 2:
        return [{"__evaluation_time__": result[0], "value": result[1]}]
    if result_type not in {"vector", "matrix"} or not isinstance(result, list):
        return None
    rows = []
    for item in result:
        if not isinstance(item, dict) or not isinstance(item.get("metric", {}), dict):
            return None
        base = {str(key): value for key, value in item.get("metric", {}).items()}
        sample_keys = (("value", "value"), ("histogram", "histogram"))
        emitted = False
        for source, target in sample_keys:
            sample = item.get(source)
            if isinstance(sample, list) and len(sample) == 2:
                rows.append({**base, "__evaluation_time__": sample[0], target: sample[1]})
                emitted = True
        range_keys = (("values", "value"), ("histograms", "histogram"))
        for source, target in range_keys:
            samples = item.get(source)
            if isinstance(samples, list):
                for sample in samples:
                    if not isinstance(sample, list) or len(sample) != 2:
                        return None
                    timestamp = _parse_epoch_seconds_ns(sample[0])
                    if timestamp is None:
                        return None
                    rows.append({**base, "timestamp": _TemporalCell(timestamp), target: sample[1]})
                emitted = True
        if not emitted:
            return None
    return rows


def _dict_rows_result(rows: list[dict[str, Any]], text: str) -> NormalizedResult:
    columns = tuple(sorted({str(key) for row in rows for key in row}))
    normalized_rows = tuple(
        tuple(_normalize_cell(row[column]) if column in row else MISSING_CELL for column in columns)
        for row in rows
    )
    return NormalizedResult(columns, normalized_rows, text, True)


def _try_delimited(text: str) -> NormalizedResult | None:
    annotated = _try_annotated_csv(text)
    if annotated is not None:
        return annotated
    # Only annotated Flux CSV has metadata lines. A literal '#' can start
    # an ordinary CSV/TSV cell, including a line inside a quoted field.
    lines = [line for line in text.split("\n") if line]
    if not lines:
        return NormalizedResult((), (), text, True)
    delimiter = "," if "," in lines[0] else "\t" if "\t" in lines[0] else None
    if delimiter is None:
        return _try_box_table(lines) or _try_openmldb_text_table(lines) or _try_psql_table(lines)
    records = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter))
    if not records:
        return None
    columns = tuple(_normalize_column(value) for value in records[0])
    rows = []
    for record in records[1:]:
        if len(record) != len(columns):
            return None
        rows.append(tuple(_normalize_cell(value) for value in record))
    columns, normalized_rows = _drop_empty_columns(columns, tuple(rows))
    return NormalizedResult(columns, normalized_rows, text, True)


def _try_single_column_table(text: str) -> NormalizedResult | None:
    # Delimiters inside a quoted CSV field are cell content, not extra
    # columns (for example a Timescale sketch). Decode quotes exactly as
    # for multi-column CSV before applying the existing value semantics.
    try:
        # Skip zero-field blank records, retaining quoted empty cells and
        # blank lines inside quoted fields.
        records = [record for record in csv.reader(io.StringIO(text), strict=True) if record]
        if not records or any(len(record) != 1 for record in records):
            return None
        # A header without a delimiter must not make malformed multi-column
        # TSV look like a single CSV cell. Quoted tabs remain valid content.
        if "\t" in text and any(
            len(record) != 1
            for record in csv.reader(io.StringIO(text), delimiter="\t", strict=True)
            if record
        ):
            return None
    except csv.Error:
        return None
    return NormalizedResult(
        (_normalize_column(records[0][0]),),
        tuple((_normalize_cell(record[0]),) for record in records[1:]),
        text,
        True,
    )


def _try_annotated_csv(text: str) -> NormalizedResult | None:
    lines = text.split("\n")
    if not any(line.startswith("#datatype,") for line in lines) or not any(
        line.startswith("#default,") for line in lines
    ):
        return None
    records: list[dict[str, str]] = []
    headers: list[tuple[str, ...]] = []
    header: tuple[str, ...] | None = None
    defaults: tuple[str, ...] = ()
    header_expected = False
    for line in lines:
        if not line:
            continue
        if line.startswith("#default"):
            raw_defaults = tuple(next(csv.reader([line])))
            defaults = ("", *raw_defaults[1:])
            header_expected = True
            continue
        if line.startswith("#"):
            continue
        raw = next(csv.reader([line]))
        if header_expected:
            header = tuple(_normalize_column(value) for value in raw)
            headers.append(header)
            if len(defaults) < len(header):
                defaults = defaults + ("",) * (len(header) - len(defaults))
            header_expected = False
            continue
        if header is None or len(raw) != len(header):
            return None
        record: dict[str, str] = {}
        for index, (column, value) in enumerate(zip(header, raw)):
            if not column:
                continue
            effective = value if value != "" else defaults[index] if index < len(defaults) and defaults[index] != "" else None
            record[column] = _normalize_cell(effective)
        records.append(record)
    if not headers:
        return None
    columns = tuple(dict.fromkeys(column for current in headers for column in current if column))
    rows = tuple(tuple(record.get(column, MISSING_CELL) for column in columns) for record in records)
    return NormalizedResult(columns, rows, text, True)


def _try_psql_table(lines: list[str]) -> NormalizedResult | None:
    if len(lines) < 3 or "|" not in lines[0] or not re.fullmatch(r"[-+ ]+", lines[1]):
        return None
    columns = tuple(_normalize_column(part) for part in lines[0].split("|"))
    rows = []
    for line in lines[2:]:
        if re.fullmatch(r"\(\d+ rows?\)", line) or "|" not in line:
            continue
        rows.append(tuple(_normalize_cell(part) for part in line.split("|")))
    return NormalizedResult(columns, tuple(rows), "\n".join(lines), True)


def _try_box_table(lines: list[str]) -> NormalizedResult | None:
    if len(lines) < 4 or not _is_box_border(lines[0]) or "|" not in lines[1]:
        return None
    columns = tuple(_normalize_column(part) for part in _split_box_row(lines[1]))
    rows = []
    for line in lines[2:]:
        if _is_box_border(line) or "|" not in line:
            continue
        rows.append(tuple(_normalize_cell(part) for part in _split_box_row(line)))
    return NormalizedResult(columns, tuple(rows), "\n".join(lines), True)


def _try_openmldb_text_table(lines: list[str]) -> NormalizedResult | None:
    is_openmldb_cli = (
        "client start in stand-alone mode" in lines
        and any(re.fullmatch(r"\d+ rows? in set", line) for line in lines)
    )
    border_pattern = r"-+(?:\s+-+)*" if is_openmldb_cli else r"-+(?:\s+-+)+"
    border_index = next(
        (index for index, line in enumerate(lines) if re.fullmatch(border_pattern, line.strip())),
        None,
    )
    if border_index is None or border_index + 2 >= len(lines):
        return None
    separator = lines[border_index + 2].strip()
    if not re.fullmatch(border_pattern, separator):
        return None
    spans = [(match.start(), match.end()) for match in re.finditer(r"-+", separator)]
    if len(spans) < (1 if is_openmldb_cli else 2):
        return None

    def cells(line: str) -> tuple[str, ...]:
        return tuple(_normalize_cell(line[start:end].strip()) for start, end in spans)

    columns = tuple(_normalize_column(value) for value in cells(lines[border_index + 1]))
    if not all(columns):
        return None
    rows = []
    for line in lines[border_index + 3 :]:
        stripped = line.strip()
        if re.fullmatch(border_pattern, stripped) or re.fullmatch(r"\d+ rows? in set", stripped):
            continue
        if stripped.startswith(("ERROR:", "Error:")):
            return None
        if len(line) < spans[-1][0]:
            continue
        rows.append(cells(line))
    return NormalizedResult(columns, tuple(rows), "\n".join(lines), True)


def _drop_empty_columns(
    columns: tuple[str, ...], rows: tuple[tuple[str, ...], ...]
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    indexes = [index for index, column in enumerate(columns) if column]
    return (
        tuple(columns[index] for index in indexes),
        tuple(tuple(row[index] for index in indexes) for row in rows),
    )


def _is_box_border(line: str) -> bool:
    return bool(re.fullmatch(r"\+[-+]+\+", line.strip()))


def _split_box_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def _clean_text(stdout: str) -> str:
    lines = []
    for line in stdout.replace("\r\n", "\n").split("\n"):
        # Tabs are structural delimiters, including empty edge cells.
        stripped = line.strip(" \r")
        if not stripped or stripped.startswith("NOTICE:"):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def _normalize_column(value: str) -> str:
    return value.strip().lower()


def _normalize_cell(value: Any) -> str:
    if isinstance(value, _TemporalCell):
        return value
    if value == NULL_CELL or value == MISSING_CELL:
        return value
    if value is None:
        return NULL_CELL
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    text = str(value).strip()
    if not text or text.lower() == "null":
        return NULL_CELL
    timestamp = _parse_timestamp_ns(text)
    if timestamp is not None:
        return _TemporalCell(timestamp)
    try:
        number = Decimal(text)
    except InvalidOperation:
        return re.sub(r"\s+", " ", text)
    if number.is_nan():
        return "NaN"
    if number == Decimal("Infinity"):
        return "Infinity"
    if number == Decimal("-Infinity"):
        return "-Infinity"
    normalized = format(number.normalize(), "f")
    return _SourceCell(normalized, text) if _PRESERVE_IDENTITY_TEXT.get() else normalized


_CONTEXTUAL_TIMESTAMP_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})"
    r"(?::(\d{2})(?:\.(\d{1,9}))?)?"
    r"([Zz]|[+-]\d{2}(?::?\d{2})?)?"
    r")?$"
)
_DOTTED_TIMESTAMP_RE = re.compile(
    r"^(\d{4})\.(\d{2})\.(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})"
    r"(?::(\d{2})(?:\.(\d{1,9}))?)?"
    r")?$"
)
_DB2_TIMESTAMP_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})-"
    r"(\d{2})\.(\d{2})\.(\d{2})(?:\.(\d{1,9}))?$"
)
_COMPACT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def _normalize_temporal_result(result: NormalizedResult) -> NormalizedResult:
    if not result.structured:
        return result
    rows = tuple(
        tuple(_normalize_temporal_cell(value) for value in row)
        for row in result.rows
    )
    return NormalizedResult(result.columns, rows, result.text, result.structured)


def _normalize_temporal_cell(value: str) -> str:
    if value in {NULL_CELL, MISSING_CELL}:
        return value
    timestamp = _parse_contextual_timestamp_ns(value)
    return _TemporalCell(timestamp) if timestamp is not None else value


def _parse_contextual_timestamp_ns(value: str) -> int | None:
    if isinstance(value, _TemporalCell):
        return value.epoch_ns
    match = _CONTEXTUAL_TIMESTAMP_RE.fullmatch(value)
    if match:
        return _timestamp_components_ns(*match.groups())
    match = _DOTTED_TIMESTAMP_RE.fullmatch(value)
    if match:
        return _timestamp_components_ns(*match.groups(), None)
    match = _DB2_TIMESTAMP_RE.fullmatch(value)
    if match:
        return _timestamp_components_ns(*match.groups(), None)
    return None


def _timestamp_components_ns(
    raw_year: str,
    raw_month: str,
    raw_day: str,
    raw_hour: str | None,
    raw_minute: str | None,
    raw_second: str | None,
    raw_fraction: str | None,
    zone: str | None,
) -> int | None:
    year, month, day = int(raw_year), int(raw_month), int(raw_day)
    hour = int(raw_hour or 0)
    minute = int(raw_minute or 0)
    second = int(raw_second or 0)
    fraction = (raw_fraction or "").ljust(9, "0")
    try:
        datetime(year, month, day, hour, minute, second)
        epoch_seconds = calendar.timegm(
            (year, month, day, hour, minute, second, 0, 0, 0)
        )
    except (OverflowError, ValueError):
        return None
    offset_seconds = _parse_utc_offset_seconds(zone) if zone else 0
    if offset_seconds is None:
        return None
    epoch_seconds -= offset_seconds
    return epoch_seconds * 1_000_000_000 + int(fraction or 0)


def _parse_compact_date_ns(value: str) -> int | None:
    match = _COMPACT_DATE_RE.fullmatch(value)
    if not match:
        return None
    return _timestamp_components_ns(*match.groups(), None, None, None, None, None)


def _parse_epoch_ns(value: str) -> int | None:
    number = _finite_decimal(value)
    if number is None:
        return None
    absolute = abs(number)
    if Decimal("1e8") <= absolute < Decimal("1e11"):
        multiplier = Decimal(1_000_000_000)
    elif (
        number == number.to_integral_value()
        and Decimal("1e11") <= absolute < Decimal("1e14")
    ):
        multiplier = Decimal(1_000_000)
    elif (
        number == number.to_integral_value()
        and Decimal("1e14") <= absolute < Decimal("1e17")
    ):
        multiplier = Decimal(1_000)
    elif (
        number == number.to_integral_value()
        and Decimal("1e17") <= absolute < Decimal("1e20")
    ):
        multiplier = Decimal(1)
    else:
        return None
    nanoseconds = number * multiplier
    if nanoseconds != nanoseconds.to_integral_value():
        return None
    return int(nanoseconds)


def _parse_epoch_seconds_ns(value: Any) -> int | None:
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    nanoseconds = number * Decimal(1_000_000_000)
    if nanoseconds != nanoseconds.to_integral_value():
        return None
    return int(nanoseconds)


def _comparison_timestamp_ns(value: str) -> int | None:
    if isinstance(value, _TemporalCell):
        return value.epoch_ns
    timestamp = _parse_contextual_timestamp_ns(value)
    if timestamp is None:
        timestamp = _parse_compact_date_ns(value)
    return timestamp if timestamp is not None else _parse_epoch_ns(value)


def _parse_utc_offset_seconds(value: str) -> int | None:
    if value.upper() == "Z":
        return 0
    sign = 1 if value[0] == "+" else -1
    compact = value[1:].replace(":", "")
    offset_hours = int(compact[:2])
    offset_minutes = int(compact[2:] or "0")
    if offset_hours > 23 or offset_minutes > 59:
        return None
    return sign * (offset_hours * 3600 + offset_minutes * 60)

_TIMESTAMP_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:?\d{2})$"
)


def _parse_timestamp_ns(value: str) -> int | None:
    match = _TIMESTAMP_RE.fullmatch(value)
    if not match:
        return None
    year, month, day, hour, minute, second = (int(value) for value in match.groups()[:6])
    fraction = (match.group(7) or "").ljust(9, "0")
    zone = match.group(8)
    try:
        datetime(year, month, day, hour, minute, second)
        epoch_seconds = calendar.timegm((year, month, day, hour, minute, second, 0, 0, 0))
    except (OverflowError, ValueError):
        return None
    if zone != "Z":
        sign = 1 if zone[0] == "+" else -1
        compact = zone[1:].replace(":", "")
        offset_hours = int(compact[:2])
        offset_minutes = int(compact[2:])
        if offset_hours > 23 or offset_minutes > 59:
            return None
        offset = offset_hours * 3600 + offset_minutes * 60
        epoch_seconds -= sign * offset
    return epoch_seconds * 1_000_000_000 + int(fraction or 0)


def _format_timestamp_ns(value: int) -> str:
    seconds, nanoseconds = divmod(value, 1_000_000_000)
    base = calendar.timegm((1970, 1, 1, 0, 0, 0, 0, 0, 0))
    # utcfromtimestamp is deliberately avoided so behavior is not affected by
    # local time zone settings.  gmtime supports the benchmark's timestamp range.
    parts = __import__("time").gmtime(base + seconds)
    rendered = (
        f"{parts.tm_year:04d}-{parts.tm_mon:02d}-{parts.tm_mday:02d}"
        f"T{parts.tm_hour:02d}:{parts.tm_min:02d}:{parts.tm_sec:02d}"
    )
    if nanoseconds:
        rendered += "." + f"{nanoseconds:09d}".rstrip("0")
    return rendered + "Z"


def _mapping(raw: Any, context: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{context} must be an object")
    return raw


def _reject_unknown(raw: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{context} contains unsupported field(s): {', '.join(unknown)}")


def _string_tuple(raw: Any, context: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,)
    if not isinstance(raw, (list, tuple)) or not all(isinstance(value, str) for value in raw):
        raise ValueError(f"{context} must be a string or list of strings")
    return tuple(raw)
