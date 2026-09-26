from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .config import DatabaseConfig, ROOT, repo_path
from .dolphindb_readonly import DolphinDBRejected, validate_dolphindb_readonly, result_rows
from .druid_sql import DruidSQLRejected, validate_druid_sql
from .riak_ts import ascii_table_to_csv, execute_riak_shell
from .temporal import bind_query
from . import resource_guard


@dataclass(frozen=True)
class QueryExecution:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    original_query: str | None = None
    executed_query: str | None = None
    evaluation_time: str | None = None
    temporal_binding: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class QueryRunner:
    def __init__(self, database: DatabaseConfig, timeout: int = 60):
        self.database = database
        self.timeout = timeout

    def execute(self, query: str, *, evaluation_time: str | None = None) -> QueryExecution:
        if resource_guard.enabled() and not resource_guard.in_worker():
            return resource_guard.execute_query(self.database, query, evaluation_time, self.timeout)
        if evaluation_time is None:
            evaluation_time = self.database.current_time
        bound = bind_query(
            query,
            engine=str(self.database.engine["name"]),
            query_language=self.database.query_language,
            evaluation_time=evaluation_time,
            timezone_name=self.database.timezone,
        )
        result = self._execute_bound(bound.executed_query, evaluation_time=evaluation_time)
        return replace(
            result,
            original_query=query,
            executed_query=bound.executed_query,
            evaluation_time=evaluation_time,
            temporal_binding=bound.binding,
        )

    def _execute_bound(self, query: str, *, evaluation_time: str | None) -> QueryExecution:
        runner = self.database.runner
        runner_type = runner["type"]
        config = runner["config"]
        if runner_type == "docker_exec":
            command = self._docker_exec_command(config, query)
            return self._run_command(command)
        if runner_type == "prometheus_http":
            return self._prometheus_http_query(config, query, evaluation_time=evaluation_time)
        if runner_type == "questdb_http":
            return self._questdb_http_query(config, query)
        if runner_type == "influxdb2_flux":
            return self._influxdb2_flux_query(config, query)
        if runner_type == "influxdb3_http_sql":
            return self._influxdb3_http_sql_query(config, query)
        if runner_type == "openmldb_cli":
            return self._openmldb_cli_query(config, query)
        if runner_type == "iotdb_cli":
            return self._iotdb_cli_query(config, query)
        if runner_type == "druid_http_sql":
            return self._druid_http_sql_query(config, query)
        if runner_type == "db2_cli":
            return self._db2_cli_query(config, query)
        if runner_type == "cratedb_http_sql":
            return self._cratedb_http_sql_query(config, query)
        if runner_type == "machbase_http_sql":
            return self._machbase_http_sql_query(config, query)
        if runner_type == "griddb_jdbc_sql":
            return self._griddb_jdbc_sql_query(config, query)
        if runner_type == "tdengine_http_sql":
            return self._tdengine_http_sql_query(config, query)
        if runner_type == "arc_http_sql":
            return self._arc_http_sql_query(config, query)
        if runner_type == "arcadedb_http_sql":
            return self._arcadedb_http_sql_query(config, query)
        if runner_type == "opengemini_http_influxql":
            return self._opengemini_http_influxql_query(config, query)
        if runner_type == "cnosdb_http_sql":
            return self._cnosdb_http_sql_query(config, query)
        if runner_type == "greptimedb_http_sql":
            return self._greptimedb_http_sql_query(config, query)
        if runner_type == "bangdb_http_sql":
            return self._bangdb_http_sql_query(config, query)
        if runner_type == "dolphindb_rest":
            return self._dolphindb_rest_query(config, query)
        if runner_type == "riak_shell_sql":
            return self._riak_shell_sql_query(config, query)
        raise ValueError(f"Unsupported runner type for {self.database.id}: {runner_type}")

    def _greptimedb_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one package-scoped read-only SQL query through GreptimeDB's HTTP API."""
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/v1/sql"))
        database = str(runner["database"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-post", base_url + endpoint, f"database={database}"]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="GreptimeDB runner only permits one read-only SELECT, WITH, or EXPLAIN statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|copy|drop|alter|create|truncate|grant|revoke|use|set|admin|flush|compact)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="GreptimeDB runner rejects multiple statements and mutation or administrative commands",
            )

        cte_names = {
            match.group(1).strip('`"').lower()
            for match in re.finditer(
                r'(?:\bwith\b|,)\s*(?:recursive\s+)?([`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)\s+as\s*\(',
                statement,
                flags=re.IGNORECASE,
            )
        }
        source_scan_statement = re.sub(
            r"\bextract\s*\([^()]*\)",
            "EXTRACT()",
            statement,
            flags=re.IGNORECASE,
        )
        source_pattern = re.compile(
            r'\b(?:from|join)\s+(?!\()((?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)(?:\s*\.\s*(?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?))?)',
            re.IGNORECASE,
        )
        sources: list[tuple[str | None, str]] = []
        for match in source_pattern.finditer(source_scan_statement):
            parts = [part.strip().strip('`"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            if len(parts) == 1 and parts[0] in cte_names:
                continue
            if len(parts) == 1:
                sources.append((None, parts[0]))
            elif len(parts) == 2:
                sources.append((parts[0], parts[1]))
            else:
                return QueryExecution(command=command, returncode=2, stdout="", stderr="Invalid GreptimeDB table source")
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="GreptimeDB runner requires a package table source",
            )
        for source_database, table in sources:
            if table not in allowed_tables or (source_database is not None and source_database != database.lower()):
                return QueryExecution(
                    command=command,
                    returncode=2,
                    stdout="",
                    stderr=f"GreptimeDB runner only permits tables {sorted(allowed_tables)!r} in database {database!r}",
                )

        parameters = urllib.parse.urlencode({"db": database, "format": "csvWithNames"})
        url = base_url + endpoint + "?" + parameters
        encoded = urllib.parse.urlencode({"sql": statement}).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "text/csv",
                "X-Greptime-Timezone": str(runner.get("timezone", "UTC")),
                "X-Greptime-Timeout": f"{self.timeout}s",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))

        stripped = raw.strip()
        if not stripped:
            return QueryExecution(command=command, returncode=1, stdout="", stderr="GreptimeDB returned an empty response")
        if stripped.startswith("{"):
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                detail = payload.get("error") or payload.get("message") or payload
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"GreptimeDB SQL error: {detail}")
        try:
            rows = [row for row in csv.reader(io.StringIO(raw)) if row]
        except csv.Error as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid GreptimeDB CSV: {exc}")
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows[1:]):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid GreptimeDB CSV result width")
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows(rows)
        return QueryExecution(command=command, returncode=0, stdout=output.getvalue(), stderr="")

    def _riak_shell_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Run one package-scoped Riak TS SQL SELECT through the official shell."""
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        container = str(runner["container"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        command = ["docker", "exec", "-i", container, str(runner.get("executable", "/usr/sbin/riak-shell"))]
        if not re.match(r"^select\b", statement, flags=re.IGNORECASE):
            return QueryExecution(command, 2, "", "Riak TS runner only permits one read-only SELECT statement")
        if ";" in statement or re.search(
            r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|show|describe|explain|use|set|shell|quit)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(command, 2, "", "Riak TS runner rejects multiple statements and mutation/admin commands")
        sources = [
            match.group(1).strip('`"').lower()
            for match in re.finditer(r'\bfrom\s+([`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)', statement, flags=re.IGNORECASE)
        ]
        if len(sources) != 1 or sources[0] not in allowed_tables:
            return QueryExecution(
                command,
                2,
                "",
                f"Riak TS runner only permits one source table from {sorted(allowed_tables)!r}",
            )
        aggregate = bool(re.search(r"\b(count|sum|avg|min|max)\s*\(", statement, flags=re.IGNORECASE))
        has_limit = bool(re.search(r"\blimit\s+[1-9][0-9]*\s*$", statement, flags=re.IGNORECASE))
        # A full-primary-key exact instant is a naturally bounded native Riak
        # lookup.  Do not reject it merely because an otherwise optional LIMIT
        # was omitted; that would make a valid target-TSDB query unavailable to
        # the benchmark and obscures an LLM's real SQL capability.  All other
        # raw reads retain the explicit buffer protection.
        exact_instant = bool(
            re.search(
                r"\b([A-Za-z_][A-Za-z0-9_]*)\s*>=\s*'([^']+)'\s+AND\s+\1\s*<=\s*'\2'",
                statement,
                flags=re.IGNORECASE,
            )
        )
        if not aggregate and not has_limit and not exact_instant:
            return QueryExecution(
                command,
                2,
                "",
                "Riak TS runner requires LIMIT for a non-aggregate SELECT unless it has identical lower and upper bounds for one exact instant",
            )
        result = execute_riak_shell(
            container=container,
            statement=statement,
            timeout=self.timeout,
            executable=str(runner.get("executable", "/usr/sbin/riak-shell")),
            config=str(runner.get("config", "/etc/riak/tsbench_riak_shell")),
        )
        if not result.ok:
            return QueryExecution(result.command, result.returncode or 1, result.stdout, result.stderr or "Riak shell query failed")
        try:
            output = ascii_table_to_csv(result.stdout)
        except ValueError as exc:
            return QueryExecution(result.command, 1, result.stdout, f"Riak shell result parsing failed: {exc}")
        return QueryExecution(result.command, 0, output, result.stderr)

    def _dolphindb_rest_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute a package-scoped analytical script through DolphinDB's native REST API."""
        base_url = str(runner["base_url"]).rstrip("/")
        database = str(runner["database"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        command = ["http-post", base_url + "/api/execute", f"database=dfs://{database}"]
        try:
            statement = validate_dolphindb_readonly(query, database, allowed_tables)
        except DolphinDBRejected as exc:
            return QueryExecution(command=command, returncode=2, stdout="", stderr=str(exc))

        try:
            secrets = _resolve_secrets(runner.get("secrets", {}))
            username = secrets[str(runner.get("username_secret", "username"))]
            password = secrets[str(runner.get("password_secret", "password"))]
        except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"DolphinDB credentials error: {exc}")

        def post(endpoint: str, body: dict[str, Any], token: str | None = None) -> tuple[dict[str, Any] | None, str, int]:
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            }
            if token:
                headers["Authorization"] = "Bearer " + token
            request = urllib.request.Request(
                base_url + endpoint,
                data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
                method="POST",
                headers=headers,
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
                return None, f"HTTP {exc.code}: {detail}", 1
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                return None, str(exc), 1
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                return None, f"Invalid DolphinDB JSON: {exc}; response={raw[:500]}", 1
            if not isinstance(payload, dict):
                return None, f"Unexpected DolphinDB response: {payload!r}", 1
            if payload.get("code") != 0:
                return payload, f"DolphinDB error: {payload.get('message', payload)}", 1
            return payload, "", 0

        login, error, code = post("/api/login", {"username": username, "password": password})
        if code or login is None:
            return QueryExecution(command=command, returncode=code or 1, stdout="", stderr=error)
        login_result = login.get("result")
        if not isinstance(login_result, list) or len(login_result) != 1 or not isinstance(login_result[0], str):
            return QueryExecution(command=command, returncode=1, stdout="", stderr="Invalid DolphinDB login result")
        result_limit = int(runner.get("result_limit", 10000))
        reject_overflow = bool(runner.get("reject_result_overflow", False))
        payload, error, code = post(
            "/api/execute",
            {"script": statement, "offset": 0, "length": result_limit + int(reject_overflow)},
            token=login_result[0],
        )
        if code or payload is None:
            return QueryExecution(command=command, returncode=code or 1, stdout="", stderr=error)

        try:
            rows = result_rows(payload.get("result"))
        except ValueError as exc:
            return QueryExecution(command=command, returncode=1, stdout=json.dumps(payload), stderr=str(exc))
        if reject_overflow and len(rows) > result_limit:
            return QueryExecution(
                command=command, returncode=1, stdout="",
                stderr=f"DolphinDB result exceeds per-question limit of {result_limit} rows; refusing truncated comparison",
            )
        if rows:
            columns = list(rows[0])
            if any(list(row) != columns for row in rows[1:]):
                return QueryExecution(command=command, returncode=1, stdout=json.dumps(payload), stderr="Inconsistent DolphinDB result columns")
        return QueryExecution(
            command=command,
            returncode=0,
            stdout=json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n",
            stderr="",
        )

    def _bangdb_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Run one package-scoped BangDB SQL-like read through the native REST API."""
        base_url = str(runner["base_url"]).rstrip("/")
        database = str(runner["database"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        endpoint = f"/db/{urllib.parse.quote(database, safe='')}/query"
        command = ["http-post", base_url + endpoint, f"database={database}"]
        if not re.match(r"^select\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="BangDB runner only permits one read-only SELECT statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|drop|alter|create|dump|truncate|grant|revoke|use|set)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="BangDB runner rejects multiple statements and mutation commands",
            )
        sources = [match.group(1).lower() for match in re.finditer(r"\bfrom\s+([A-Za-z_][A-Za-z0-9_]*)", statement, re.IGNORECASE)]
        if len(sources) != 1 or sources[0] not in allowed_tables:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr=f"BangDB runner only permits one source table from {sorted(allowed_tables)!r}",
            )

        request = urllib.request.Request(
            base_url + endpoint,
            data=json.dumps({"sql": statement}, separators=(",", ":")).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid BangDB JSON: {exc}")
        if not isinstance(payload, dict):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected BangDB response")
        if "error" in payload or ("msg" in payload and "rows" not in payload and "retval" not in payload):
            return QueryExecution(
                command=command,
                returncode=1,
                stdout=raw,
                stderr=f"BangDB query error: {payload.get('error') or payload.get('msg')}",
            )
        if "retval" in payload:
            value = payload["retval"]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid BangDB count result")
            return QueryExecution(command=command, returncode=0, stdout=f"count\n{value}\n", stderr="")

        rows = payload.get("rows")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid BangDB row result")
        documents: list[dict[str, Any]] = []
        columns: list[str] = []
        for row in rows:
            value = row.get("v")
            if not isinstance(value, str):
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr="BangDB row is missing document JSON")
            try:
                document = json.loads(value)
            except json.JSONDecodeError as exc:
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid BangDB document JSON: {exc}")
            if not isinstance(document, dict):
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr="BangDB document is not an object")
            documents.append(document)
            for name in document:
                if name not in columns:
                    columns.append(name)
        if not columns:
            columns = ["_pk"]
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        for document in documents:
            writer.writerow([_bangdb_cell(document.get(column)) for column in columns])
        return QueryExecution(command=command, returncode=0, stdout=output.getvalue(), stderr="")

    def _cnosdb_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one package-scoped, read-only SQL statement through CnosDB's REST API."""
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/api/v1/sql"))
        database = str(runner["database"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-post", base_url + endpoint, f"database={database}"]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="CnosDB runner only permits one read-only SELECT, WITH, or EXPLAIN statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|copy|drop|alter|create|truncate|grant|revoke|use|set|compact|recover)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="CnosDB runner rejects multiple statements and mutation commands",
            )

        cte_names = {
            match.group(1).strip('`"').lower()
            for match in re.finditer(
                r'(?:\bwith\b|,)\s*(?:recursive\s+)?([`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)\s+as\s*\(',
                statement,
                flags=re.IGNORECASE,
            )
        }
        source_scan_statement = re.sub(
            r"\bextract\s*\([^()]*\)",
            "EXTRACT()",
            statement,
            flags=re.IGNORECASE,
        )
        source_pattern = re.compile(
            r'\b(?:from|join)\s+(?!\()((?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)(?:\s*\.\s*(?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?))?)',
            re.IGNORECASE,
        )
        sources: list[tuple[str | None, str]] = []
        for match in source_pattern.finditer(source_scan_statement):
            parts = [part.strip().strip('`"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            if len(parts) == 1 and parts[0] in cte_names:
                continue
            if len(parts) == 1:
                sources.append((None, parts[0]))
            elif len(parts) == 2:
                sources.append((parts[0], parts[1]))
            else:
                return QueryExecution(command=command, returncode=2, stdout="", stderr="Invalid CnosDB table source")
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="CnosDB runner requires a package table source",
            )
        for source_database, table in sources:
            if table not in allowed_tables or (source_database is not None and source_database != database.lower()):
                return QueryExecution(
                    command=command,
                    returncode=2,
                    stdout="",
                    stderr=f"CnosDB runner only permits tables {sorted(allowed_tables)!r} in database {database!r}",
                )

        query_parameters = {"db": database}
        if "target_partitions" in runner:
            partitions = int(runner["target_partitions"])
            if partitions < 1:
                raise ValueError("CnosDB target_partitions must be positive")
            query_parameters["target_partitions"] = str(partitions)
        parameters = urllib.parse.urlencode(query_parameters)
        url = base_url + endpoint + "?" + parameters
        request = urllib.request.Request(
            url,
            data=statement.encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "text/plain; charset=utf-8",
                "Accept": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        username = str(runner.get("username", "root"))
        password = str(runner.get("password", ""))
        basic = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        request.add_header("Authorization", f"Basic {basic}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
                headers = getattr(response, "headers", {})
                complete_empty_response = (
                    getattr(response, "status", None) == 200
                    and headers.get("Content-Length") == "0"
                    and headers.get("Content-Type", "").split(";", 1)[0].strip().lower() == "application/json"
                    and raw == ""
                )
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            # CnosDB 2.4 emits a complete HTTP 200 / length 0 body for no rows.
            # Preserve that as an empty result; gold-empty rejection remains in
            # the evaluator, before executing or comparing the generated query.
            payload = [] if complete_empty_response else json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid CnosDB JSON: {exc}")
        if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected CnosDB query response")
        if payload:
            columns = set(payload[0])
            if any(set(row) != columns for row in payload[1:]):
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr="CnosDB returned inconsistent columns")
        return QueryExecution(
            command=command,
            returncode=0,
            stdout=json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            stderr="",
        )

    def _opengemini_http_influxql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one package-scoped, read-only InfluxQL query through openGemini."""
        base_url = str(runner["base_url"]).rstrip("/")
        database = str(runner["database"])
        allowed_measurements = {str(name).lower() for name in runner.get("measurements", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-get", base_url + "/query", f"database={database}"]
        if ";" in statement:
            return QueryExecution(command=command, returncode=2, stdout="", stderr="openGemini runner permits exactly one statement")
        if re.search(
            r"\b(into|insert|delete|drop|create|alter|grant|revoke|set|kill)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="openGemini runner rejects mutations and administrative commands",
            )

        is_select = re.match(r"^select\b", statement, flags=re.IGNORECASE) is not None
        allowed_show = re.match(
            r"^show\s+(measurements|field\s+keys|tag\s+keys|tag\s+values|series(?:\s+cardinality)?)\b",
            statement,
            flags=re.IGNORECASE,
        )
        if not is_select and not allowed_show:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="openGemini runner only permits read-only SELECT and package metadata SHOW queries",
            )

        identifier = r'(?:(?:"[^"]+")|(?:[A-Za-z_][A-Za-z0-9_-]*))'
        source_pattern = re.compile(rf"\bfrom\s+({identifier}(?:\s*\.\s*{identifier}){{0,2}})", re.IGNORECASE)
        sources: list[list[str]] = []
        for match in source_pattern.finditer(statement):
            parts = [part.strip().strip('"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            sources.append(parts)
        if is_select and not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="openGemini runner requires a package measurement source",
            )
        for parts in sources:
            if parts[-1] not in allowed_measurements or (len(parts) == 3 and parts[0] != database.lower()):
                return QueryExecution(
                    command=command,
                    returncode=2,
                    stdout="",
                    stderr=f"openGemini runner only permits measurements {sorted(allowed_measurements)!r} in database {database!r}",
                )
        on_databases = {
            value.strip('"').lower()
            for value in re.findall(rf"\bon\s+({identifier})", statement, flags=re.IGNORECASE)
        }
        if any(value != database.lower() for value in on_databases):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr=f"openGemini runner only permits database {database!r}",
            )

        encoded = urllib.parse.urlencode({"db": database, "epoch": "ns", "q": statement})
        url = base_url + str(runner.get("endpoint", "/query")) + "?" + encoded
        request = urllib.request.Request(
            url,
            method="GET",
            headers={"Accept": "application/json", "User-Agent": "tsdb-nlq-benchmark/0.1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid openGemini JSON: {exc}")
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected openGemini response")
        for result in payload["results"]:
            if not isinstance(result, dict):
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected openGemini result")
            if result.get("error"):
                return QueryExecution(
                    command=command,
                    returncode=1,
                    stdout=raw,
                    stderr=f"openGemini InfluxQL error: {result['error']}",
                )

        series_rows = [
            series
            for result in payload["results"]
            for series in result.get("series", [])
        ]
        if not series_rows:
            return QueryExecution(command=command, returncode=0, stdout=raw.rstrip("\r\n") + "\n", stderr="")
        if any(not isinstance(series, dict) for series in series_rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid openGemini series result")
        tag_columns = sorted({str(key) for series in series_rows for key in series.get("tags", {})})
        value_columns = series_rows[0].get("columns")
        if not isinstance(value_columns, list) or not all(isinstance(column, str) for column in value_columns):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid openGemini columns")
        if any(series.get("columns") != value_columns for series in series_rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Inconsistent openGemini series columns")

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(tag_columns + value_columns)
        for series in series_rows:
            tags = series.get("tags", {})
            values = series.get("values", [])
            if not isinstance(tags, dict) or not isinstance(values, list):
                return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid openGemini series values")
            for row in values:
                if not isinstance(row, list) or len(row) != len(value_columns):
                    return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid openGemini row width")
                writer.writerow([_opengemini_cell(tags.get(key)) for key in tag_columns] + [_opengemini_cell(value) for value in row])
        return QueryExecution(command=command, returncode=0, stdout=output.getvalue(), stderr="")

    def _arc_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one package-scoped, read-only statement through Arc's native JSON API."""
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/api/v1/query"))
        database = str(runner["database"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-post", base_url + endpoint, f"database={database}"]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="Arc runner only permits one read-only SELECT, WITH, or EXPLAIN statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|copy|attach|detach|drop|alter|create|truncate|grant|revoke|install|load|export|import|call|pragma|set|reset)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="Arc runner rejects multiple statements, mutations, and external-access commands",
            )

        cte_names = {
            match.group(1).strip('`"').lower()
            for match in re.finditer(
                r'(?:\bwith\b|,)\s*(?:recursive\s+)?([`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)\s+as\s*\(',
                statement,
                flags=re.IGNORECASE,
            )
        }
        source_scan_statement = re.sub(
            r"\bextract\s*\([^()]*\)",
            "EXTRACT()",
            statement,
            flags=re.IGNORECASE,
        )
        source_pattern = re.compile(
            r'\b(?:from|join)\s+(?!\()((?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)(?:\s*\.\s*(?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?))?)',
            re.IGNORECASE,
        )
        sources: list[list[str]] = []
        for match in source_pattern.finditer(source_scan_statement):
            parts = [part.strip().strip('`"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            if len(parts) == 1 and parts[0] in cte_names:
                continue
            sources.append(parts)
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="Arc runner requires a package measurement source",
            )
        for parts in sources:
            if len(parts) != 2 or parts[0] != database.lower() or parts[1] not in allowed_tables:
                return QueryExecution(
                    command=command,
                    returncode=2,
                    stdout="",
                    stderr=f"Arc runner only permits measurements {sorted(allowed_tables)!r} in database {database!r}",
                )

        url = base_url + endpoint
        request = urllib.request.Request(
            url,
            data=json.dumps({"sql": statement, "format": "json"}).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        token = runner.get("token")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid Arc JSON: {exc}")
        if not isinstance(payload, dict):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected Arc query response")
        if payload.get("error"):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Arc SQL error: {payload['error']}")
        columns = payload.get("columns")
        rows = payload.get("data")
        if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns) or not isinstance(rows, list):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected Arc query result")
        if any(not isinstance(row, list) or len(row) != len(columns) for row in rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Arc returned an invalid row width")
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_arc_cell(value) for value in row])
        return QueryExecution(command=command, returncode=0, stdout=output.getvalue(), stderr="")

    def _tdengine_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one package-scoped, read-only query through taosAdapter REST SQL."""
        base_url = str(runner["base_url"]).rstrip("/")
        database = str(runner["database"])
        endpoint = str(runner.get("endpoint", f"/rest/sql/{database}"))
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-post", base_url + endpoint, f"database={database}"]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="TDengine runner only permits one read-only SELECT, WITH, or EXPLAIN statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|use|flush|compact|balance|kill)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="TDengine runner rejects multiple statements and mutation commands",
            )

        cte_names = {
            match.group(1).strip('`"').lower()
            for match in re.finditer(
                r'(?:\bwith\b|,)\s*(?:recursive\s+)?([`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)\s+as\s*\(',
                statement,
                flags=re.IGNORECASE,
            )
        }
        # EXTRACT(<unit> FROM <expression>) contains FROM as scalar syntax.
        source_scan_statement = re.sub(
            r"\bextract\s*\([^()]*\)",
            "EXTRACT()",
            statement,
            flags=re.IGNORECASE,
        )
        source_pattern = re.compile(
            r'\b(?:from|join)\s+(?!\()((?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?)(?:\s*\.\s*(?:[`"]?[A-Za-z_][A-Za-z0-9_]*[`"]?))?)',
            re.IGNORECASE,
        )
        sources: list[tuple[str | None, str]] = []
        for match in source_pattern.finditer(source_scan_statement):
            parts = [part.strip().strip('`"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            if len(parts) == 1 and parts[0] in cte_names:
                continue
            if len(parts) == 1:
                sources.append((None, parts[0]))
            elif len(parts) == 2:
                sources.append((parts[0], parts[1]))
            else:
                return QueryExecution(command=command, returncode=2, stdout="", stderr="Invalid TDengine table source")
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="TDengine runner requires a package table source",
            )
        for source_database, table in sources:
            if table not in allowed_tables or (source_database is not None and source_database != database.lower()):
                return QueryExecution(
                    command=command,
                    returncode=2,
                    stdout="",
                    stderr=f"TDengine runner only permits tables {sorted(allowed_tables)!r} in database {database!r}",
                )

        url = base_url + endpoint
        request = urllib.request.Request(
            url,
            data=statement.encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "text/plain; charset=utf-8",
                "Accept": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        username = str(runner.get("username", "root"))
        password = str(runner.get("password", "taosdata"))
        basic = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        request.add_header("Authorization", f"Basic {basic}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid TDengine JSON: {exc}")
        if not isinstance(payload, dict):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected TDengine response")
        if payload.get("code") not in (0, "0"):
            detail = payload.get("desc") or payload.get("message") or "unknown SQL error"
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"TDengine SQL error: {detail}")
        column_meta = payload.get("column_meta")
        rows = payload.get("data")
        if not isinstance(column_meta, list) or not isinstance(rows, list):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected TDengine query result")
        columns = [item[0] for item in column_meta if isinstance(item, list) and item and isinstance(item[0], str)]
        if len(columns) != len(column_meta) or any(not isinstance(row, list) or len(row) != len(columns) for row in rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="TDengine returned an invalid row width")
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_tdengine_cell(value) for value in row])
        return QueryExecution(command=command, returncode=0, stdout=output.getvalue(), stderr="")

    def _griddb_jdbc_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one package-scoped, read-only query with GridDB's JDBC driver."""
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip()
        if statement.endswith(";"):
            statement = statement[:-1].strip()
        command_prefix = [
            "docker",
            "exec",
            str(runner["container"]),
            "java",
            "-cp",
            str(runner.get(
                "classpath",
                "/opt/tsbench-griddb/classes:/usr/griddb-5.6.0/bin/gridstore.jar:/usr/griddb-5.6.0/bin/gridstore-jdbc.jar",
            )),
            "GridDBTool",
            "query",
        ]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command_prefix,
                returncode=2,
                stdout="",
                stderr="GridDB runner only permits read-only SELECT, WITH, or EXPLAIN statements",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|merge|drop|alter|create|replace|truncate|grant|revoke|call)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command_prefix,
                returncode=2,
                stdout="",
                stderr="GridDB runner rejects multiple statements and mutation commands",
            )

        allowed = {str(name).lower() for name in runner.get("tables", [])}
        ctes = {
            name.lower()
            for name in re.findall(r"(?:\bwith\b|,)\s*([a-z_][a-z0-9_]*)\s+as\s*\(", statement, flags=re.IGNORECASE)
        }
        sources = {
            name.lower()
            for name in re.findall(
                r"\b(?:from|join)\s+(?:public\.)?[\"`]?([a-z_][a-z0-9_]*)[\"`]?",
                statement,
                flags=re.IGNORECASE,
            )
        }
        unexpected = sorted(sources - allowed - ctes)
        if not sources or unexpected:
            detail = f"; got {unexpected!r}" if unexpected else ""
            return QueryExecution(
                command=command_prefix,
                returncode=2,
                stdout="",
                stderr=f"GridDB runner only permits reads from package tables {sorted(allowed)!r}{detail}",
            )

        encoded = base64.urlsafe_b64encode(statement.encode("utf-8")).decode("ascii").rstrip("=")
        return self._run_command([*command_prefix, encoded])

    def _run_command(self, command: list[str]) -> QueryExecution:
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=self.timeout,
            )
        except FileNotFoundError as exc:
            return QueryExecution(command=command, returncode=127, stdout="", stderr=str(exc))
        except subprocess.TimeoutExpired as exc:
            return QueryExecution(
                command=command,
                returncode=124,
                stdout=exc.stdout or "",
                stderr=exc.stderr or f"Timed out after {self.timeout}s",
            )
        return QueryExecution(
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    def _docker_exec_command(self, runner: dict[str, Any], query: str) -> list[str]:
        secrets = _resolve_secrets(runner.get("secrets", {}))
        values = {"query": query, **secrets}
        inner = [_format_arg(arg, values) for arg in runner["command"]]
        return ["docker", "exec", runner["container"], *inner]

    def _db2_cli_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one read-only Db2 query and return a real DEL result with column names.

        Db2's command-line table renderer is intended for humans and pads values with
        spaces.  We use the native EXPORT utility for CSV data and DESCRIBE for the
        column names; both statements run inside the fixed Db2 container/database.
        """
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        if not re.match(r"^(select|with|values|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=["docker", "exec", "-i", str(runner["container"])],
                returncode=2,
                stdout="",
                stderr="Db2 runner only permits read-only SELECT, WITH, VALUES, or EXPLAIN statements",
            )
        if ";" in statement or re.search(r"\b(insert|update|delete|merge|drop|alter|create|import|load|export|call)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=["docker", "exec", "-i", str(runner["container"])],
                returncode=2,
                stdout="",
                stderr="Db2 runner rejects multiple statements and mutation commands",
            )

        container = str(runner["container"])
        database = str(runner["database"])
        command = ["docker", "exec", container, "su", "-", "db2inst1", "-c", "db2 -stf <temporary-file>"]
        export_path = f"/tmp/tsbench-query-{os.getpid()}-{time.monotonic_ns()}.csv"
        script = (
            f"CONNECT TO {database};\n"
            f"EXPORT TO {export_path} OF DEL {statement};\n"
            "CONNECT RESET;\n"
        )
        exported = self._db2_run_script(container, script, "export", command)
        if exported.returncode != 0:
            return QueryExecution(command=command, returncode=exported.returncode or 1, stdout=exported.stdout, stderr=exported.stderr or exported.stdout)

        describe_script = f"CONNECT TO {database};\nDESCRIBE {statement};\nCONNECT RESET;\n"
        described = self._db2_run_script(container, describe_script, "describe", command)
        if described.returncode != 0:
            return QueryExecution(command=command, returncode=described.returncode or 1, stdout=described.stdout, stderr=described.stderr or described.stdout)

        try:
            copied = subprocess.run(
                ["docker", "exec", container, "cat", export_path],
                cwd=ROOT,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=self.timeout,
            )
        finally:
            subprocess.run(["docker", "exec", container, "rm", "-f", export_path], cwd=ROOT, capture_output=True, timeout=10)
        if copied.returncode != 0:
            return QueryExecution(command=command, returncode=copied.returncode, stdout=copied.stdout, stderr=copied.stderr)
        columns = _db2_describe_columns(described.stdout)
        if not columns:
            return QueryExecution(command=command, returncode=1, stdout=described.stdout, stderr="Db2 DESCRIBE returned no column names")
        rows = copied.stdout
        parsed = csv.reader(io.StringIO(rows))
        width = len(columns)
        if any(len(row) != width for row in parsed):
            return QueryExecution(command=command, returncode=1, stdout=rows, stderr="Db2 EXPORT returned an unexpected column count")
        return QueryExecution(command=command, returncode=0, stdout=csv_with_header(columns, rows), stderr="")

    def _db2_run_script(self, container: str, script: str, label: str, command: list[str]) -> subprocess.CompletedProcess[str]:
        """Run Db2 CLP against a temporary file copied into the container.

        The Db2 11.5 CLP does not accept '-' as the -f filename, so stdin cannot
        be used for scripts.  The temporary file is removed in all cases.
        """
        remote = f"/tmp/tsbench-query-{os.getpid()}-{time.monotonic_ns()}-{label}.sql"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".sql", delete=False) as handle:
            handle.write(script)
            local = Path(handle.name)
        local.chmod(0o644)
        try:
            copied = subprocess.run(["docker", "cp", str(local), f"{container}:{remote}"], cwd=ROOT, text=True, capture_output=True, timeout=30)
            if copied.returncode != 0:
                return subprocess.CompletedProcess(command, copied.returncode, copied.stdout, copied.stderr)
            return subprocess.run(
                ["docker", "exec", container, "su", "-", "db2inst1", "-c", f"db2 -stf {remote}"],
                cwd=ROOT,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=self.timeout,
            )
        except FileNotFoundError as exc:
            return subprocess.CompletedProcess(command, 127, "", str(exc))
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(command, 124, exc.stdout or "", exc.stderr or f"Timed out after {self.timeout}s")
        finally:
            local.unlink(missing_ok=True)
            subprocess.run(["docker", "exec", container, "rm", "-f", remote], cwd=ROOT, capture_output=True, timeout=30)

    def _influxdb2_flux_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Run a read-only Flux query constrained to one package-owned bucket."""
        bucket = str(runner["bucket"])
        command_prefix = [
            "docker",
            "exec",
            str(runner["container"]),
            "influx",
            "query",
            "--org",
            str(runner["org"]),
            "--raw",
        ]
        forbidden = re.search(r"(?:\|>\s*)?(?:influxdb\.)?to\s*\(", query, flags=re.IGNORECASE)
        if forbidden:
            return QueryExecution(
                command=command_prefix,
                returncode=2,
                stdout="",
                stderr="InfluxDB 2 Flux runner rejects write operations",
            )
        raw_buckets = re.findall(
            r'\bfrom\s*\(\s*bucket\s*:\s*("(?:[^"\\]|\\.)*")',
            query,
            flags=re.IGNORECASE,
        )
        try:
            buckets = [json.loads(value) for value in raw_buckets]
        except json.JSONDecodeError:
            buckets = []
        if not buckets:
            return QueryExecution(
                command=command_prefix,
                returncode=2,
                stdout="",
                stderr="InfluxDB 2 Flux runner requires a literal from(bucket: ...) source",
            )
        unexpected = sorted({value for value in buckets if value != bucket})
        if unexpected:
            return QueryExecution(
                command=command_prefix,
                returncode=2,
                stdout="",
                stderr=f"InfluxDB 2 Flux runner only permits bucket {bucket!r}; got {unexpected!r}",
            )
        return self._run_command([*command_prefix, query])

    def _prometheus_http_query(
        self,
        runner: dict[str, Any],
        query: str,
        *,
        evaluation_time: str | None,
    ) -> QueryExecution:
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/api/v1/query"))
        url = base_url + endpoint
        params = {"query": query}
        effective_time = evaluation_time if evaluation_time is not None else runner.get("time")
        if effective_time is not None:
            params["time"] = str(effective_time)
        if runner.get("query_timeout") is not None:
            params["timeout"] = str(runner["query_timeout"])
        encoded = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            url,
            data=encoded.encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        command = ["http-post", url, encoded]
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                stdout = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        return QueryExecution(command=command, returncode=0, stdout=stdout, stderr="")

    def _questdb_http_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/exec"))
        encoded = urllib.parse.urlencode({"query": query})
        url = base_url + endpoint + "?" + encoded
        request = urllib.request.Request(
            url,
            method="GET",
            headers={"User-Agent": "tsdb-nlq-benchmark/0.1"},
        )
        command = ["http-get", base_url + endpoint, encoded]
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                stdout = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))

        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=stdout, stderr=f"Invalid QuestDB JSON: {exc}")
        if isinstance(payload, dict) and payload.get("error"):
            position = payload.get("position")
            suffix = f" at position {position}" if position is not None else ""
            return QueryExecution(
                command=command,
                returncode=1,
                stdout=stdout,
                stderr=f"QuestDB query error{suffix}: {payload['error']}",
            )
        if not isinstance(payload, dict) or not isinstance(payload.get("columns"), list) or not isinstance(
            payload.get("dataset"), list
        ):
            return QueryExecution(
                command=command,
                returncode=1,
                stdout=stdout,
                stderr="Unexpected QuestDB response: missing columns or dataset",
            )
        return QueryExecution(command=command, returncode=0, stdout=stdout, stderr="")

    def _influxdb3_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute SQL using InfluxDB 3's native query HTTP API.

        CSV is deliberately requested here: it preserves column names and scalar types in
        a format already understood by the benchmark result normalizer, while avoiding a
        dependency on a CLI installed on the host.
        """
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/api/v3/query_sql"))
        params = {
            "db": str(runner["database"]),
            "q": query,
            "format": "csv",
        }
        encoded = urllib.parse.urlencode(params)
        url = base_url + endpoint + "?" + encoded
        headers = {
            "Accept": "text/csv",
            "User-Agent": "tsdb-nlq-benchmark/0.1",
        }
        token = runner.get("token")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(url, method="GET", headers=headers)
        command = ["http-get", base_url + endpoint, urllib.parse.urlencode({"db": params["db"], "q": query})]
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                stdout = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        if not stdout.strip():
            return QueryExecution(command=command, returncode=1, stdout="", stderr="InfluxDB 3 returned an empty CSV response")
        return QueryExecution(command=command, returncode=0, stdout=stdout, stderr="")

    def _openmldb_cli_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Run one read-only statement through the native OpenMLDB standalone CLI."""
        normalized = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().lower()
        if not re.match(r"^(select|show|desc|describe|explain|with)\b", normalized):
            return QueryExecution(
                command=["docker", "exec", str(runner["container"])],
                returncode=2,
                stdout="",
                stderr="OpenMLDB runner only permits read-only SQL statements",
            )
        command = [
            "docker",
            "exec",
            str(runner["container"]),
            str(runner.get("executable", "/opt/openmldb/bin/openmldb")),
            "--host",
            str(runner.get("host", "127.0.0.1")),
            "--port",
            str(runner.get("port", 6527)),
            "--database",
            str(runner["database"]),
            "--cmd",
            query,
        ]
        result = self._run_command(command)
        if result.returncode == 0 and re.search(r"(?:^|\n)(?:ERROR|Error):", result.stdout):
            return QueryExecution(command=command, returncode=1, stdout=result.stdout, stderr="OpenMLDB SQL error")
        return result

    def _iotdb_cli_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Run an isolated, read-only IoTDB tree-model query through its native CLI.

        IoTDB's CLI renders result sets as an ASCII table. Convert that real CLI output
        to CSV so the benchmark's common result normalizer preserves headers and NULLs.
        """
        normalized = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip()
        statement = normalized.rstrip(";").strip()
        if not re.match(r"^(select|show|desc|describe|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=["docker", "exec", str(runner["container"])],
                returncode=2,
                stdout="",
                stderr="IoTDB runner only permits read-only queries",
            )
        if ";" in statement:
            return QueryExecution(
                command=["docker", "exec", str(runner["container"])],
                returncode=2,
                stdout="",
                stderr="IoTDB runner permits exactly one statement",
            )

        root_path = str(runner["root_path"]).rstrip(".")
        paths = re.findall(r"\broot(?:\.[A-Za-z0-9_*]+)+", statement, flags=re.IGNORECASE)
        if not paths or any(path.lower() != root_path.lower() and not path.lower().startswith(root_path.lower() + ".") for path in paths):
            return QueryExecution(
                command=["docker", "exec", str(runner["container"])],
                returncode=2,
                stdout="",
                stderr=f"IoTDB runner only permits paths under {root_path}",
            )

        command = [
            "docker",
            "exec",
            str(runner["container"]),
            str(runner.get("executable", "/iotdb/sbin/start-cli.sh")),
            "-h",
            str(runner.get("host", "127.0.0.1")),
            "-p",
            str(runner.get("port", 6667)),
            "-u",
            str(runner.get("username", "root")),
            "-pw",
            str(runner.get("password", "root")),
            "-e",
            statement,
        ]
        result = self._run_command(command)
        if result.returncode != 0:
            return result
        if re.search(r"(?:^|\n)(?:Error|ERROR|Exception|Msg:)", result.stdout):
            return QueryExecution(command=command, returncode=1, stdout=result.stdout, stderr="IoTDB SQL error")
        from .iotdb_protocol import IoTDBProtocolError

        try:
            csv_output = _iotdb_cli_table_to_csv(result.stdout, query=statement)
        except IoTDBProtocolError as exc:
            return QueryExecution(command=command, returncode=1, stdout=result.stdout,
                                  stderr=f"IoTDB protocol error: {exc}")
        if csv_output is None:
            return QueryExecution(
                command=command,
                returncode=1,
                stdout=result.stdout,
                stderr="IoTDB CLI did not return a parseable table",
            )
        return QueryExecution(command=command, returncode=0, stdout=csv_output, stderr=result.stderr)

    def _druid_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one read-only Druid SQL query constrained to its datasource."""
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/druid/v2/sql/"))
        datasource = str(runner["datasource"])
        try:
            validated = validate_druid_sql(query, datasource)
        except DruidSQLRejected as exc:
            return QueryExecution(
                command=["http-post", base_url + endpoint],
                returncode=2,
                stdout="",
                stderr=str(exc),
            )
        statement = validated.statement
        url = base_url + endpoint
        encoded = json.dumps(
            {
                "query": statement,
                "context": {"sqlTimeZone": self.database.timezone},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        command = ["http-post", url, f"datasource={datasource}"]
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                stdout = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=stdout, stderr=f"Invalid Druid JSON: {exc}")
        if isinstance(payload, dict) and (payload.get("error") or payload.get("errorMessage")):
            detail = payload.get("error") or payload.get("errorMessage")
            return QueryExecution(command=command, returncode=1, stdout=stdout, stderr=f"Druid SQL error: {detail}")
        if not isinstance(payload, list):
            return QueryExecution(command=command, returncode=1, stdout=stdout, stderr="Unexpected Druid SQL response")
        return QueryExecution(command=command, returncode=0, stdout=stdout, stderr="")

    def _cratedb_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one read-only CrateDB statement inside a package-owned schema."""
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/_sql"))
        schema = str(runner["schema"])
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-post", base_url + endpoint, f"schema={schema}"]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="CrateDB runner only permits one read-only SELECT, WITH, or EXPLAIN statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|copy|refresh|optimize|drop|alter|create|grant|revoke|set|reset)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="CrateDB runner rejects multiple statements and mutation commands",
            )

        cte_names = {
            match.group(1).lower()
            for match in re.finditer(r'(?:\bwith\b|,)\s*(?:recursive\s+)?("?[A-Za-z_][A-Za-z0-9_]*"?)\s+as\s*\(', statement, flags=re.IGNORECASE)
        }
        source_pattern = re.compile(
            r'\b(?:from|join)\s+(?!\()((?:"[^"]+"|[A-Za-z_][A-Za-z0-9_]*)(?:\s*\.\s*(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_]*))?)',
            re.IGNORECASE,
        )
        # EXTRACT(<unit> FROM <expression>) contains a syntactic FROM that is
        # not a table source. Mask these scalar expressions before enforcing
        # the package table allowlist; the original statement is still sent
        # unchanged to CrateDB.
        source_scan_statement = re.sub(
            r"\bextract\s*\([^()]*\)",
            "EXTRACT()",
            statement,
            flags=re.IGNORECASE,
        )
        # UNNEST(<array>) is a built-in table function, not a separately
        # addressable relation. Keep scanning its argument for nested FROM/JOIN
        # clauses, but mask the function name so it is not mistaken for a table.
        source_scan_statement = re.sub(
            r"\b(?:(?:cross\s+)?join|from)\s+unnest\s*\(",
            "FROM (",
            source_scan_statement,
            flags=re.IGNORECASE,
        )
        sources = []
        for match in source_pattern.finditer(source_scan_statement):
            parts = [part.strip().strip('"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            sources.append(parts)
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="CrateDB runner requires a table source",
            )
        for parts in sources:
            if len(parts) == 1:
                source = parts[0]
                if source not in allowed_tables and source not in cte_names:
                    return QueryExecution(
                        command=command,
                        returncode=2,
                        stdout="",
                        stderr=f"CrateDB runner only permits tables in schema {schema!r}; got {source!r}",
                    )
            elif len(parts) == 2:
                source_schema, source = parts
                qualified_source = f"{source_schema}.{source}"
                if (
                    (source_schema == schema.lower() and source not in allowed_tables)
                    or (source_schema != schema.lower() and qualified_source not in allowed_tables)
                ):
                    return QueryExecution(
                        command=command,
                        returncode=2,
                        stdout="",
                        stderr=f"CrateDB runner only permits tables in schema {schema!r}",
                    )
            else:
                return QueryExecution(command=command, returncode=2, stdout="", stderr="Invalid CrateDB table source")

        url = base_url + endpoint
        request = urllib.request.Request(
            url,
            data=json.dumps({"stmt": statement}).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Default-Schema": schema,
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid CrateDB JSON: {exc}")
        if isinstance(payload, dict) and payload.get("error"):
            error = payload["error"]
            detail = error.get("message") if isinstance(error, dict) else str(error)
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"CrateDB SQL error: {detail}")
        columns = payload.get("cols") if isinstance(payload, dict) else None
        rows = payload.get("rows") if isinstance(payload, dict) else None
        if not isinstance(columns, list) or not isinstance(rows, list):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected CrateDB response")
        if any(not isinstance(row, list) or len(row) != len(columns) for row in rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="CrateDB returned an invalid row width")
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cratedb_cell(value) for value in row])
        return QueryExecution(command=command, returncode=0, stdout=output.getvalue(), stderr="")

    def _arcadedb_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute a package-scoped, read-only ArcadeDB SQL query over HTTP/JSON."""
        base_url = str(runner["base_url"]).rstrip("/")
        database = str(runner["database"])
        allowed_types = {str(type_name).lower() for type_name in runner.get("types", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        endpoint = f"/api/v1/query/{urllib.parse.quote(database, safe='')}"
        command = ["http-post", base_url + endpoint, f"database={database}"]

        statement_kind = re.match(r"^(select|match)\b", statement, flags=re.IGNORECASE)
        if statement_kind is None:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="ArcadeDB runner only permits one read-only SELECT or MATCH statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|create|drop|alter|truncate|move|grant|revoke|backup|restore|import|export|script|eval|execute|load|save)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="ArcadeDB runner rejects multiple statements, mutations, and external-access commands",
            )

        kind = statement_kind.group(1).lower()
        if kind == "select":
            source_scan_statement = re.sub(
                r"\bextract\s*\([^()]*\)",
                "EXTRACT()",
                statement,
                flags=re.IGNORECASE,
            )
            sources = [
                match.group(1).strip("`").lower()
                for match in re.finditer(
                    r"\bfrom\s+(?!\()(`?[A-Za-z_][A-Za-z0-9_]*`?)",
                    source_scan_statement,
                    flags=re.IGNORECASE,
                )
            ]
        else:
            sources = [
                match.group(1).strip("`").lower()
                for match in re.finditer(
                    r"\btype\s*:\s*(`?[A-Za-z_][A-Za-z0-9_]*`?)",
                    statement,
                    flags=re.IGNORECASE,
                )
            ]
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="ArcadeDB runner requires an explicit package type source",
            )
        unexpected = sorted({source for source in sources if source not in allowed_types})
        if unexpected:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr=f"ArcadeDB runner only permits types {sorted(allowed_types)!r}; got {unexpected!r}",
            )

        try:
            secrets = _resolve_secrets(runner.get("secrets", {}))
            username = str(runner.get("username", "root"))
            password = secrets[str(runner.get("password_secret", "password"))]
        except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"ArcadeDB credentials error: {exc}")

        authorization = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        body = {
            "language": "sql",
            "command": statement,
            "serializer": "record",
            "limit": int(runner.get("result_limit", 20000)),
        }
        request = urllib.request.Request(
            base_url + endpoint,
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": "Basic " + authorization,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid ArcadeDB JSON: {exc}")
        if not isinstance(payload, dict):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Unexpected ArcadeDB response")
        if payload.get("error"):
            detail = payload.get("detail") or payload.get("error")
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"ArcadeDB SQL error: {detail}")
        rows = payload.get("result")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid ArcadeDB record result")
        return QueryExecution(
            command=command,
            returncode=0,
            stdout=json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n",
            stderr="",
        )

    def _machbase_http_sql_query(self, runner: dict[str, Any], query: str) -> QueryExecution:
        """Execute one read-only SQL statement through Machbase Neo's HTTP API.

        The native endpoint accepts DDL and DML as well as SELECT, so the benchmark
        runner applies a conservative statement and table allowlist before sending
        the query.  CSV output preserves column names, NULLs, and numeric precision
        for the common result normalizer.
        """
        base_url = str(runner["base_url"]).rstrip("/")
        endpoint = str(runner.get("endpoint", "/db/query"))
        allowed_tables = {str(table).lower() for table in runner.get("tables", [])}
        statement = re.sub(r"(?:--[^\n]*|/\*.*?\*/)", " ", query, flags=re.DOTALL).strip().rstrip(";").strip()
        command = ["http-post", base_url + endpoint, f"tables={','.join(sorted(allowed_tables))}"]
        if not re.match(r"^(select|with|explain)\b", statement, flags=re.IGNORECASE):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="Machbase Neo runner only permits one read-only SELECT, WITH, or EXPLAIN statement",
            )
        if ";" in statement or re.search(
            r"\b(insert|update|delete|append|drop|alter|create|truncate|exec|grant|revoke|import|export)\b",
            statement,
            flags=re.IGNORECASE,
        ):
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="Machbase Neo runner rejects multiple statements and mutation commands",
            )

        cte_names = {
            match.group(1).strip('"').lower()
            for match in re.finditer(
                r'(?:\bwith\b|,)\s*(?:recursive\s+)?("?[A-Za-z_][A-Za-z0-9_]*"?)\s+as\s*\(',
                statement,
                flags=re.IGNORECASE,
            )
        }
        source_scan_statement = re.sub(
            r"\bextract\s*\([^()]*\)",
            "EXTRACT()",
            statement,
            flags=re.IGNORECASE,
        )
        source_pattern = re.compile(
            r'\b(?:from|join)\s+(?!\()((?:"[^"]+"|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\.\s*(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_$]*))?)',
            re.IGNORECASE,
        )
        sources: list[str] = []
        for match in source_pattern.finditer(source_scan_statement):
            parts = [part.strip().strip('"').lower() for part in re.split(r"\s*\.\s*", match.group(1))]
            source = parts[-1]
            if source not in cte_names:
                sources.append(source)
        if not sources:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr="Machbase Neo runner requires a table source",
            )
        unexpected = sorted({source for source in sources if source not in allowed_tables})
        if unexpected:
            return QueryExecution(
                command=command,
                returncode=2,
                stdout="",
                stderr=f"Machbase Neo runner only permits tables {sorted(allowed_tables)!r}; got {unexpected!r}",
            )

        url = base_url + endpoint
        encoded = urllib.parse.urlencode(
            {
                "q": statement,
                "format": "csv",
                "timeformat": str(runner.get("timeformat", "ns")),
                "tz": str(runner.get("timezone", "UTC")),
                "rownum": "false",
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "text/csv",
                "User-Agent": "tsdb-nlq-benchmark/0.1",
            },
        )
        token = runner.get("token")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = resource_guard.read_bounded(response).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = resource_guard.read_bounded(exc, 1024 * 1024).decode("utf-8", errors="replace")
            return QueryExecution(command=command, returncode=1, stdout="", stderr=f"HTTP {exc.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            return QueryExecution(command=command, returncode=1, stdout="", stderr=str(exc))

        stripped = raw.strip()
        if not stripped:
            return QueryExecution(command=command, returncode=1, stdout="", stderr="Machbase Neo returned an empty response")
        if stripped.startswith("{"):
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and payload.get("success") is False:
                return QueryExecution(
                    command=command,
                    returncode=1,
                    stdout=raw,
                    stderr=f"Machbase Neo SQL error: {payload.get('reason', 'unknown error')}",
                )
        try:
            rows = [row for row in csv.reader(io.StringIO(raw)) if row]
        except csv.Error as exc:
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr=f"Invalid Machbase Neo CSV: {exc}")
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows[1:]):
            return QueryExecution(command=command, returncode=1, stdout=raw, stderr="Invalid Machbase Neo CSV result width")
        return QueryExecution(command=command, returncode=0, stdout=raw.rstrip("\r\n") + "\n", stderr="")


def _iotdb_cli_table_to_csv(stdout: str, *, query: str | None = None) -> str | None:
    from .iotdb_protocol import cli_table_to_csv

    return cli_table_to_csv(stdout, query=query)


def _db2_describe_columns(stdout: str) -> list[str]:
    names = []
    for line in stdout.splitlines():
        match = re.match(r"\s*sqlname\s*=\s*(.+?)\s*$", line, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip().strip('"')
            if value:
                names.append(value)
    if names:
        return names
    # Some Db2 fix packs emit the compact Column Information table instead.
    in_columns = False
    for line in stdout.splitlines():
        if line.strip().lower() == "column information":
            in_columns = True
            continue
        if not in_columns or not line.strip() or set(line.strip()) <= {"-"}:
            continue
        cells = re.split(r"\s{2,}", line.strip())
        if cells and cells[0].isdigit() and len(cells) >= 5:
            # Db2 11.5 emits: SQL type, type name, length, column name,
            # name length.  The column name is the fourth cell.
            names.append(cells[3])
        elif cells and cells[0].isdigit() and len(cells) >= 2:
            names.append(cells[1])
    return names


def csv_with_header(columns: list[str], rows: str) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    output.write(rows)
    if rows and not rows.endswith("\n"):
        output.write("\n")
    return output.getvalue()


def _cratedb_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=isinstance(value, dict))
    return value


def _tdengine_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _arc_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=isinstance(value, dict))
    return value


def _bangdb_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def _opengemini_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _resolve_secrets(specs: dict[str, Any]) -> dict[str, str]:
    values = {}
    for name, spec in specs.items():
        if spec.get("kind") == "json_file":
            path = repo_path(spec["path"])
            values[name] = _read_json_key(path, spec["key"])
        else:
            raise ValueError(f"Unsupported secret kind for {name}: {spec.get('kind')}")
    return values


def _read_json_key(path: Path, key: str) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return str(data[key])
    except KeyError as exc:
        raise KeyError(f"Missing key {key!r} in {path}") from exc


def _format_arg(arg: str, values: dict[str, str]) -> str:
    result = arg
    for key, value in values.items():
        result = result.replace("{" + key + "}", value)
    return result
