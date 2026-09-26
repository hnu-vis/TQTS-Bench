"""Conservative decoding of native IoTDB tree CLI transport artifacts.

This module does not normalize arbitrary CSV NULLs. A sparse selector envelope
is recognized only from the executed SELECT and the native CLI result schema.
Native TOP_K/BOTTOM_K emit selected non-null points; their alignment holes are
not observed NULL values. Other expressions, FILL and mixed projections retain
their original rows and NULLs.
"""
from __future__ import annotations

import csv
import io
import re


class IoTDBProtocolError(ValueError):
    """Ambiguous or contradictory native result coordinates."""


_BORDER = re.compile(r"^\+(?:-+\+)+$")
_COST = re.compile(r"^It costs [0-9.]+s$", re.I)


def _select_items(query: str) -> list[str]:
    """Read only the SELECT list, respecting nesting and SQL quoted tokens.

    Not a SQL rewrite/parser: an uncertain syntax disables sparse decoding.
    """
    start = re.match(r"\s*select\s+", query, re.I)
    if not start:
        return []
    level, quote, begin, i = 0, None, start.end(), start.end()
    items = []
    while i < len(query):
        c = query[i]
        if quote:
            if c == quote:
                if i + 1 < len(query) and query[i + 1] == quote:
                    i += 2
                    continue
                quote = None
            elif c == "\\":
                i += 2
                continue
        elif c in "'\"`":
            quote = c
        elif c == "(":
            level += 1
        elif c == ")":
            level -= 1
            if level < 0:
                return []
        elif level == 0 and c == ",":
            items.append(query[begin:i].strip())
            begin = i + 1
        elif level == 0 and re.match(r"\s+from\s", query[i:], re.I):
            items.append(query[begin:i].strip())
            return items
        i += 1
    return []


def _selector(expr: str) -> tuple[str, str | None] | None:
    match = re.match(r"\s*(top_k|bottom_k)\s*\(", expr, re.I)
    if not match:
        return None
    level, quote, i = 1, None, match.end()
    while i < len(expr):
        c = expr[i]
        if quote:
            if c == quote:
                if i + 1 < len(expr) and expr[i + 1] == quote:
                    i += 2
                    continue
                quote = None
            elif c == "\\":
                i += 2
                continue
        elif c in "'\"`":
            quote = c
        elif c == "(":
            level += 1
        elif c == ")":
            level -= 1
            if level == 0:
                rest = expr[i + 1:].strip()
                if not rest:
                    return match.group(1).lower(), None
                alias = re.fullmatch(r"as\s+(`(?:``|[^`])+`|[A-Za-z_][A-Za-z0-9_]*)", rest, re.I)
                if alias:
                    return match.group(1).lower(), alias.group(1).strip('`').replace('``', '`').lower()
                return None
        i += 1
    return None


def _selector_columns(header: list[str], query: str | None) -> tuple[list[int], list[int]] | None:
    if not query or re.search(r"\b(fill|disable\s+align|into)\b", query, re.I):
        return None
    items = _select_items(query)
    selected = [_selector(item) for item in items]
    if not selected or any(item is None for item in selected):
        return None
    # A bare path can be TEXT, including the literal string "null" that the CLI
    # renders indistinguishably from a hole. Require a known numeric producer;
    # the admitted built-ins cannot emit a textual "null" observation.
    numeric_input = re.compile(r"\s*(?:top_k|bottom_k)\s*\(\s*(?:abs|diff|difference|avg|sum|stddev|stddev_pop|stddev_samp|variance|var_pop|var_samp)\s*\(", re.I)
    if not all(numeric_input.match(item) for item in items):
        return None
    names = [name.strip().lower() for name in header]
    if names.count('time') != 1 or len(set(names)) != len(names):
        return None
    key_indexes = [i for i, name in enumerate(names) if name in {'time', 'device'}]
    value_indexes = [i for i in range(len(header)) if i not in key_indexes]
    aliases = {item[1] for item in selected if item[1]}
    functions = {item[0] for item in selected}
    for i in value_indexes:
        inferred = _selector(header[i])
        if names[i] not in aliases and (inferred is None or inferred[0] not in functions):
            return None
    return (key_indexes, value_indexes) if value_indexes else None


def _merge_selector_fragments(header: list[str], rows: list[list[str]], query: str | None) -> list[list[str]]:
    envelope = _selector_columns(header, query)
    if envelope is None:
        return rows
    keys, values = envelope
    merged: dict[tuple[str, ...], list[str]] = {}
    occupied: set[tuple[tuple[str, ...], int]] = set()
    for row in rows:
        key = tuple(row[i] for i in keys)
        if any(v.lower() == 'null' or not v for v in key):
            raise IoTDBProtocolError('selector result has a missing Time/Device coordinate')
        present = [i for i in values if row[i].lower() != 'null']
        if not present:
            # Proven absent selector output, not a general all-NULL row rule.
            continue
        target = merged.setdefault(key, [row[i] if i in keys else 'null' for i in range(len(header))])
        for i in present:
            coordinate = (key, i)
            if coordinate in occupied:
                raise IoTDBProtocolError(f'duplicate selector coordinate {key!r}/{header[i]!r}')
            occupied.add(coordinate)
            target[i] = row[i]
    return list(merged.values())


def cli_table_to_csv(stdout: str, *, query: str | None = None) -> str | None:
    """Decode one CLI table, including its explicitly framed continuation pages."""
    lines = [line.strip() for line in stdout.splitlines()]
    header = None
    rows = []
    page_boundary = True
    previous_cost = False
    for i, line in enumerate(lines):
        if _COST.fullmatch(line):
            previous_cost = True
            continue
        if _BORDER.fullmatch(line):
            if previous_cost or (i > 0 and _BORDER.fullmatch(lines[i - 1])):
                page_boundary = True
            continue
        if not (line.startswith('|') and line.endswith('|')):
            if line:
                previous_cost = False
            continue
        cells = [cell.strip() for cell in line[1:-1].split('|')]
        framed = i > 0 and i + 1 < len(lines) and _BORDER.fullmatch(lines[i - 1]) and _BORDER.fullmatch(lines[i + 1])
        if header is None:
            header = cells
            page_boundary = False
        elif page_boundary and framed:
            if cells != header:
                raise IoTDBProtocolError('continuation page has a different header')
            page_boundary = False
        else:
            rows.append(cells)
        previous_cost = False
    if not header or any(len(row) != len(header) for row in rows):
        return None
    rows = _merge_selector_fragments(header, rows, query)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()
