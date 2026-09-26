from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Callable, Iterable
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class BoundQuery:
    original_query: str
    executed_query: str
    evaluation_time: str | None
    binding: str | None


@dataclass(frozen=True)
class EvaluationClock:
    raw: str
    instant: datetime
    fraction_ns: int
    timezone_name: str

    @classmethod
    def from_rfc3339(cls, raw: str, timezone_name: str | None) -> "EvaluationClock":
        match = re.fullmatch(
            r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})",
            raw,
        )
        if match is None:
            raise ValueError(f"evaluation_time must be a timezone-aware RFC3339 timestamp: {raw!r}")
        fraction = match.group(3) or ""
        microseconds = (fraction + "000000")[:6]
        normalized = f"{match.group(1)}T{match.group(2)}.{microseconds}{'+00:00' if match.group(4) == 'Z' else match.group(4)}"
        instant = datetime.fromisoformat(normalized).astimezone(timezone.utc)
        return cls(
            raw=raw,
            instant=instant,
            fraction_ns=int((fraction + "000000000")[:9]),
            timezone_name=timezone_name or "UTC",
        )

    @property
    def local(self) -> datetime:
        return self.instant.astimezone(ZoneInfo(self.timezone_name))

    @property
    def epoch_millis(self) -> int:
        seconds = int(self.instant.timestamp())
        return seconds * 1000 + self.fraction_ns // 1_000_000

    def utc_rfc3339(self, precision: int | None = None) -> str:
        return self._format(self.instant, "T", precision, include_offset=True)

    def utc_sql(self, precision: int = 6) -> str:
        return self._format(self.instant, " ", precision, include_offset=True)

    def local_sql(self, precision: int = 6, include_offset: bool = False) -> str:
        return self._format(self.local, " ", precision, include_offset=include_offset)

    def local_date(self) -> str:
        return self.local.strftime("%Y-%m-%d")

    def local_time(self, precision: int = 6, include_offset: bool = False) -> str:
        value = self._fraction(precision)
        rendered = self.local.strftime("%H:%M:%S") + value
        if include_offset:
            rendered += self.local.strftime("%z")[:3] + ":" + self.local.strftime("%z")[3:]
        return rendered

    def dolphindb_timestamp(self, precision: int) -> str:
        return self.local.strftime("%Y.%m.%dT%H:%M:%S") + self._fraction(precision)

    def _format(self, value: datetime, separator: str, precision: int | None, *, include_offset: bool) -> str:
        rendered = value.strftime(f"%Y-%m-%d{separator}%H:%M:%S")
        if precision is None:
            fraction = f"{self.fraction_ns:09d}".rstrip("0")
            rendered += f".{fraction}" if fraction else ""
        else:
            rendered += self._fraction(precision)
        if include_offset:
            offset = value.strftime("%z")
            rendered += "Z" if offset == "+0000" and separator == "T" else offset[:3] + ":" + offset[3:]
        return rendered

    def _fraction(self, precision: int) -> str:
        if precision <= 0:
            return ""
        return "." + f"{self.fraction_ns:09d}"[:precision]


Replacement = tuple[re.Pattern[str], Callable[[re.Match[str]], str]]


def bind_query(
    query: str,
    *,
    engine: str,
    query_language: str,
    evaluation_time: str | None,
    timezone_name: str | None,
) -> BoundQuery:
    if evaluation_time is None:
        return BoundQuery(query, query, None, None)

    clock = EvaluationClock.from_rfc3339(evaluation_time, timezone_name)
    language = query_language.casefold()
    engine = engine.casefold()

    if language == "flux":
        executed = inject_flux_now(query, clock.utc_rfc3339())
        if executed != query:
            binding = "flux_option_now"
        elif _flux_has_option_now(query):
            binding = "query_defined_option_now"
        else:
            binding = "not_required"
        return BoundQuery(query, executed, evaluation_time, binding)
    if language in {"promql", "metricsql"}:
        if engine == "m3db":
            executed = _strip_redundant_m3db_at_modifier(query, clock)
            binding = (
                "m3db_at_modifier_to_native_query_parameter"
                if executed != query
                else "native_query_parameter"
            )
            return BoundQuery(query, executed, evaluation_time, binding)
        return BoundQuery(query, query, evaluation_time, "native_query_parameter")
    if language == "influxql":
        executed = _rewrite_sql(query, _influxql_replacements(clock), mask_regex_literals=True)
        return BoundQuery(query, executed, evaluation_time, "dialect_rewrite")

    replacements: list[Replacement]
    if engine in {"timescaledb", "postgresql"}:
        replacements = _postgres_replacements(clock)
    elif engine == "influxdb_3":
        replacements = _datafusion_replacements(clock, timestamp_style="literal")
    elif engine == "questdb":
        replacements = _function_replacements(
            clock,
            timestamp="CAST('" + clock.utc_rfc3339(6) + "' AS TIMESTAMP)",
            function_names=("now",),
        )
    elif engine == "apache_iotdb":
        replacements = _function_replacements(
            clock,
            timestamp=clock.utc_sql(3),
            function_names=("now",),
        )
    elif engine == "apache_druid":
        replacements = _standard_keyword_replacements(
            clock,
            timestamp="TIMESTAMP '" + clock.local_sql(3) + "'",
            date="DATE '" + clock.local_date() + "'",
        )
    elif engine == "ibm_db2":
        replacements = _db2_replacements(clock)
    elif engine == "cratedb":
        replacements = _crate_replacements(clock)
    elif engine == "machbase_neo":
        replacements = _machbase_replacements(clock)
    elif engine == "griddb":
        replacements = _function_replacements(
            clock,
            timestamp="TIMESTAMP('" + clock.utc_rfc3339(3) + "')",
            function_names=("now",),
        )
    elif engine == "tdengine":
        replacements = _tdengine_replacements(clock)
    elif engine == "arc":
        replacements = _duckdb_replacements(clock)
    elif engine == "cnosdb":
        replacements = _datafusion_replacements(clock, timestamp_style="cast")
    elif engine == "dolphindb":
        replacements = _dolphindb_replacements(clock)
    elif engine == "arcadedb":
        replacements = _arcadedb_replacements(clock)
    elif engine == "greptimedb":
        replacements = _datafusion_replacements(clock, timestamp_style="literal")
    else:
        # OpenMLDB, BangDB, and Riak TS do not expose a documented current-time
        # expression in the benchmarked dialect. The model can still compile a
        # relative request to absolute bounds using the visible current_time.
        replacements = []

    executed = _rewrite_sql(query, replacements, mask_backticks=engine != "dolphindb")
    if not replacements:
        binding = "model_absolute_time"
    else:
        binding = "dialect_rewrite" if executed != query else "not_required"
    return BoundQuery(query, executed, evaluation_time, binding)


def inject_flux_now(query: str, evaluation_time: str) -> str:
    if _flux_has_option_now(query) or not _flux_depends_on_now(query):
        return query

    lines = query.splitlines(keepends=True)
    if not lines:
        return f"option now = () => {evaluation_time}\n"

    insertion = 0
    in_block_comment = False
    for line in lines:
        stripped = line.strip()
        if in_block_comment:
            insertion += len(line)
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            insertion += len(line)
            in_block_comment = "*/" not in stripped
            continue
        if not stripped or stripped.startswith("//"):
            insertion += len(line)
            continue
        if re.match(r"^(?:package\s+[A-Za-z_][A-Za-z0-9_]*|import\s+\"(?:[^\"\\]|\\.)+\")\s*$", stripped):
            insertion += len(line)
            continue
        break

    prefix = query[:insertion]
    suffix = query[insertion:]
    if prefix and not prefix.endswith(("\n", "\r")):
        prefix += "\n"
    injected = f"option now = () => {evaluation_time}\n"
    return prefix + injected + suffix


def _strip_redundant_m3db_at_modifier(query: str, clock: EvaluationClock) -> str:
    """Bind an M3DB-incompatible PromQL ``@`` through the native time parameter.

    M3DB 1.5 embeds a PromQL engine with the ``@`` modifier disabled.  Removing
    the modifier is semantics-preserving only when its numeric timestamp is
    exactly the instant already supplied to the HTTP query API.  Other engines,
    timestamps, and symbolic modifiers remain untouched.
    """

    evaluation_seconds = Decimal(int(clock.instant.timestamp())) + Decimal(
        clock.fraction_ns
    ).scaleb(-9)
    pattern = re.compile(
        r"(?<![\w.])@\s*(?P<timestamp>[+-]?(?:\d+(?:\.\d*)?|\.\d+))"
        r"(?![\w.])"
    )
    masked = _mask_non_code(query, mask_regex_literals=False, mask_backticks=False)
    matches: list[tuple[int, int]] = []
    for match in pattern.finditer(masked):
        try:
            timestamp = Decimal(match.group("timestamp"))
        except InvalidOperation:
            continue
        if timestamp == evaluation_seconds:
            start = match.start()
            while start > 0 and query[start - 1] in " \t":
                start -= 1
            matches.append((start, match.end()))

    executed = query
    for start, end in reversed(matches):
        executed = executed[:start] + executed[end:]
    return executed


def _flux_has_option_now(query: str) -> bool:
    masked = _mask_non_code(query, mask_regex_literals=True)
    return re.search(r"(?<![\w$.])option\s+now\s*=", masked, flags=re.IGNORECASE) is not None


def _flux_depends_on_now(query: str) -> bool:
    masked = _mask_non_code(query, mask_regex_literals=True)
    if re.search(r"(?<![\w$.])now\s*\(\s*\)", masked, flags=re.IGNORECASE):
        return True
    # A negative duration passed to range is evaluated relative to Flux's now
    # option even when the query does not spell out now().
    return re.search(
        r"(?<![\w$.])range\s*\([^)]*\b(?:start|stop)\s*:\s*-\s*"
        r"\d+(?:\.\d+)?\s*(?:ns|us|ms|mo|s|m|h|d|w|y)"
        r"(?:\d+(?:\.\d+)?\s*(?:ns|us|ms|mo|s|m|h|d|w|y))*\b",
        masked,
        flags=re.IGNORECASE | re.DOTALL,
    ) is not None


def _postgres_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = "TIMESTAMPTZ '" + clock.utc_sql(6) + "'"
    local_timestamp = "TIMESTAMP '" + clock.local_sql(6) + "'"
    return [
        _functions(("now", "transaction_timestamp", "statement_timestamp", "clock_timestamp"), timestamp),
        _keyword(r"CURRENT_TIMESTAMP(?:\s*\(\s*\d+\s*\))?", timestamp),
        _keyword(r"CURRENT_DATE", "DATE '" + clock.local_date() + "'"),
        _keyword(r"CURRENT_TIME(?:\s*\(\s*\d+\s*\))?", "TIME WITH TIME ZONE '" + clock.local_time(6, True) + "'"),
        _keyword(r"LOCALTIMESTAMP(?:\s*\(\s*\d+\s*\))?", local_timestamp),
        _keyword(r"LOCALTIME(?:\s*\(\s*\d+\s*\))?", "TIME '" + clock.local_time(6) + "'"),
    ]


def _datafusion_replacements(clock: EvaluationClock, *, timestamp_style: str) -> list[Replacement]:
    if timestamp_style == "literal":
        timestamp = "TIMESTAMP '" + clock.utc_rfc3339(9) + "'"
    else:
        timestamp = "CAST('" + clock.utc_rfc3339(9) + "' AS TIMESTAMP)"
    return [
        _functions(("now", "current_timestamp"), timestamp),
        _functions(("current_date", "today"), "DATE '" + clock.local_date() + "'"),
        _functions(("current_time",), "TIME '" + clock.local_time(9) + "'"),
        _keyword(r"CURRENT_TIMESTAMP", timestamp),
        _keyword(r"CURRENT_DATE", "DATE '" + clock.local_date() + "'"),
        _keyword(r"CURRENT_TIME", "TIME '" + clock.local_time(9) + "'"),
    ]


def _standard_keyword_replacements(
    clock: EvaluationClock,
    *,
    timestamp: str,
    date: str,
) -> list[Replacement]:
    return [
        _keyword(r"CURRENT_TIMESTAMP", timestamp),
        _keyword(r"CURRENT_DATE", date),
    ]


def _db2_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = "TIMESTAMP('" + clock.local_sql(6) + "')"
    date = "DATE('" + clock.local_date() + "')"
    time = "TIME('" + clock.local_time(0) + "')"
    return [
        _keyword(r"CURRENT(?:\s+|_)TIMESTAMP(?:\s*\(\s*\d*\s*\))?", timestamp),
        _keyword(r"CURRENT(?:\s+|_)DATE", date),
        _keyword(r"CURRENT(?:\s+|_)TIME", time),
    ]


def _crate_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = "CAST('" + clock.utc_rfc3339(3) + "' AS TIMESTAMP WITH TIME ZONE)"
    date = "DATE '" + clock.local_date() + "'"
    return [
        _functions(("now",), timestamp),
        _functions(("curdate",), date),
        _keyword(r"CURRENT_TIMESTAMP(?:\s*\(\s*\d+\s*\))?", timestamp),
        _keyword(r"CURRENT_DATE", date),
    ]


def _machbase_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = "TO_DATE('" + clock.instant.strftime("%Y-%m-%d %H:%M:%S") + "', 'YYYY-MM-DD HH24:MI:SS')"
    return [
        _functions(("now", "sysdate"), timestamp),
        _keyword(r"SYSDATE", timestamp),
    ]


def _tdengine_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = "CAST('" + clock.utc_rfc3339(9) + "' AS TIMESTAMP)"
    today = "CAST('" + clock.local_date() + "T00:00:00" + clock.local.strftime("%z")[:3] + ":" + clock.local.strftime("%z")[3:] + "' AS TIMESTAMP)"
    return [
        _optional_empty_call("NOW", timestamp),
        _optional_empty_call("TODAY", today),
    ]


def _duckdb_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = "TIMESTAMPTZ '" + clock.utc_sql(6) + "'"
    date = "DATE '" + clock.local_date() + "'"
    return [
        _functions(("now", "get_current_timestamp"), timestamp),
        _functions(("today",), date),
        _keyword(r"CURRENT_TIMESTAMP", timestamp),
        _keyword(r"CURRENT_DATE", date),
    ]


def _dolphindb_replacements(clock: EvaluationClock) -> list[Replacement]:
    timestamp = clock.dolphindb_timestamp(3)
    nanotimestamp = clock.dolphindb_timestamp(9)
    date = clock.local.strftime("%Y.%m.%d")
    return [
        _pattern(r"(?<![\w$.])now\s*\(\s*true\s*\)", nanotimestamp),
        _pattern(r"(?<![\w$.])now\s*\(\s*(?:false\s*)?\)", timestamp),
        _functions(("today",), date),
    ]


def _arcadedb_replacements(clock: EvaluationClock) -> list[Replacement]:
    local = clock.local_sql(3)
    timestamp = "date('" + local + "', 'yyyy-MM-dd HH:mm:ss.SSS', '" + clock.timezone_name.replace("'", "''") + "')"
    return [
        _functions(("sysdate",), timestamp),
        _functions(("date",), timestamp),
    ]


def _influxql_replacements(clock: EvaluationClock) -> list[Replacement]:
    return [_functions(("now",), "'" + clock.utc_rfc3339() + "'")]


def _function_replacements(
    clock: EvaluationClock,
    *,
    timestamp: str,
    function_names: Iterable[str],
) -> list[Replacement]:
    del clock
    return [_functions(function_names, timestamp)]


def _functions(names: Iterable[str], replacement: str) -> Replacement:
    alternatives = "|".join(re.escape(name) for name in names)
    return _pattern(rf"(?<![\w$.])(?:{alternatives})\s*\(\s*\)", replacement)


def _optional_empty_call(name: str, replacement: str) -> Replacement:
    return _pattern(rf"(?<![\w$.]){re.escape(name)}(?:\s*\(\s*\))?(?![\w$])", replacement)


def _keyword(expression: str, replacement: str) -> Replacement:
    return _pattern(rf"(?<![\w$.])(?:{expression})(?![\w$])", replacement)


def _pattern(expression: str, replacement: str) -> Replacement:
    return re.compile(expression, re.IGNORECASE), lambda _match: replacement


def _rewrite_sql(
    query: str,
    replacements: Iterable[Replacement],
    *,
    mask_regex_literals: bool = False,
    mask_backticks: bool = True,
) -> str:
    replacements = list(replacements)
    if not replacements:
        return query
    masked = _mask_non_code(
        query,
        mask_regex_literals=mask_regex_literals,
        mask_backticks=mask_backticks,
    )
    matches: list[tuple[int, int, Callable[[re.Match[str]], str], re.Match[str]]] = []
    for pattern, render in replacements:
        for match in pattern.finditer(masked):
            matches.append((match.start(), match.end(), render, match))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    accepted: list[tuple[int, int, Callable[[re.Match[str]], str], re.Match[str]]] = []
    cursor = -1
    for item in matches:
        if item[0] < cursor:
            continue
        accepted.append(item)
        cursor = item[1]

    result = query
    for start, end, render, match in reversed(accepted):
        result = result[:start] + render(match) + result[end:]
    return result


def _mask_non_code(query: str, *, mask_regex_literals: bool, mask_backticks: bool = True) -> str:
    masked = list(query)
    index = 0
    length = len(query)

    def hide(start: int, end: int) -> None:
        for position in range(start, end):
            if query[position] not in "\r\n":
                masked[position] = " "

    while index < length:
        if query.startswith("--", index) or query.startswith("//", index) or query[index] == "#":
            end = query.find("\n", index)
            end = length if end < 0 else end
            hide(index, end)
            index = end
            continue
        if query.startswith("/*", index):
            end = query.find("*/", index + 2)
            end = length if end < 0 else end + 2
            hide(index, end)
            index = end
            continue
        if query[index] == "$":
            delimiter_match = re.match(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$", query[index:])
            if delimiter_match:
                delimiter = delimiter_match.group(0)
                end = query.find(delimiter, index + len(delimiter))
                end = length if end < 0 else end + len(delimiter)
                hide(index, end)
                index = end
                continue
        if query[index] in "'\"" or (mask_backticks and query[index] == "`"):
            quote = query[index]
            end = index + 1
            while end < length:
                if query[end] == "\\" and end + 1 < length:
                    end += 2
                    continue
                if query[end] == quote:
                    if end + 1 < length and query[end + 1] == quote:
                        end += 2
                        continue
                    end += 1
                    break
                end += 1
            hide(index, end)
            index = end
            continue
        if query[index] == "[":
            end = query.find("]", index + 1)
            end = length if end < 0 else end + 1
            hide(index, end)
            index = end
            continue
        if mask_regex_literals and query[index] == "/":
            end = index + 1
            escaped = False
            while end < length and query[end] not in "\r\n":
                if query[end] == "/" and not escaped:
                    end += 1
                    break
                escaped = query[end] == "\\" and not escaped
                if query[end] != "\\":
                    escaped = False
                end += 1
            if end <= length and end > index + 1 and query[end - 1] == "/":
                hide(index, end)
                index = end
                continue
        index += 1
    return "".join(masked)
