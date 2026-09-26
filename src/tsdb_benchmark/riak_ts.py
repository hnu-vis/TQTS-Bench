"""Small, typed bridge to the official Riak TS ``riak-shell`` client."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass

ASCII_TABLE_LINE = re.compile(r"^\|.*\|\s*$")
ERROR_LINE = re.compile(
    r"(?:^|\s)(?:error|exception|invalid query|is corrupted|does not exist|unable to connect|not implemented)(?:\s|:|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RiakShellExecution:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not has_query_error(self.stdout, self.stderr)


def _split_sql_statements(text: str) -> list[str]:
    """Split the limited SQL accepted by a package without touching quoted text."""
    statements: list[str] = []
    start = 0
    in_quote = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "'":
            if in_quote and index + 1 < len(text) and text[index + 1] == "'":
                index += 2
                continue
            in_quote = not in_quote
        elif char == ";" and not in_quote:
            statement = text[start : index + 1].strip()
            if statement:
                statements.append(statement)
            start = index + 1
        index += 1
    trailing = text[start:].strip()
    if trailing:
        if in_quote:
            raise ValueError("unterminated SQL string literal")
        statements.append(trailing + ";")
    if not statements:
        raise ValueError("no SQL statements supplied")
    return statements


def _replay_log(statements: list[str]) -> str:
    # Riak shell's replay reader uses Erlang ``file:consult/1``.  It does not
    # accept the human-readable shell history display; each term also carries
    # the original result (which replay deliberately ignores).
    return "".join(f"{{{{command, {json.dumps(statement)}}}, {{result, \"\"}}}}.\n" for statement in statements)


def _is_shell_instance_conflict(stdout: str, stderr: str) -> bool:
    return "An instance of riak-shell is already running" in stdout or "An instance of riak-shell is already running" in stderr


def execute_riak_shell(
    container: str,
    statement: str,
    timeout: int,
    executable: str = "/usr/sbin/riak-shell",
    config: str = "/etc/riak/tsbench_riak_shell",
) -> RiakShellExecution:
    """Run official ``riak-shell -f`` replay without shell interpolation.

    ``riak-shell`` is intentionally interactive when fed stdin.  Its documented
    replay mode exits after the supplied history log, so it is safe for loaders
    and benchmark runners and does not leave a second shell process behind.
    """
    try:
        replay = _replay_log(_split_sql_statements(statement))
    except ValueError as exc:
        return RiakShellExecution([], 1, "", str(exc))
    remote_path = f"/tmp/tsbench-riak-shell-{next(tempfile._get_candidate_names())}.log"
    # Riak shell's default local Erlang node name is fixed as
    # ``riak_shell@127.0.0.1``.  A just-finished client can remain registered
    # briefly, so use an ephemeral client-side name while keeping the configured
    # target node fixed.  This is a shell client identity, not a Riak database
    # node or a data namespace.
    node_name = "tsbench_" + remote_path.rsplit("-", 1)[-1].removesuffix(".log") + "@127.0.0.1"
    command = ["docker", "exec", container, executable, "-c", config, "-n", node_name, "-f", remote_path]
    local_path = ""
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".log", delete=False) as handle:
            handle.write(replay)
            local_path = handle.name
        # Docker preserves source permissions for ``docker cp``.  riak-shell
        # drops to the riak service account before it calls file:consult/1.
        os.chmod(local_path, 0o644)
        copied = subprocess.run(
            ["docker", "cp", local_path, f"{container}:{remote_path}"],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=min(timeout, 60),
        )
        if copied.returncode != 0:
            return RiakShellExecution(command, copied.returncode, copied.stdout, copied.stderr)
        completed = None
        for attempt in range(8):
            completed = subprocess.run(
                command,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=timeout,
            )
            if not _is_shell_instance_conflict(completed.stdout, completed.stderr):
                break
            if attempt == 7:
                break
            # Riak shell uses a fixed local Erlang node name and can leave it
            # registered briefly after a completed replay.  Wait rather than
            # racing a second client or killing another package's shell.
            time.sleep(1)
    except subprocess.TimeoutExpired as exc:
        return RiakShellExecution(command, 124, exc.stdout or "", f"Riak shell timed out after {timeout}s")
    except OSError as exc:
        return RiakShellExecution(command, 1, "", str(exc))
    finally:
        if local_path:
            try:
                os.unlink(local_path)
            except OSError:
                pass
        subprocess.run(
            ["docker", "exec", "--user", "root", container, "rm", "-f", remote_path],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=30,
        )
    # Riak TS 1.5.2's non-interactive shell process exits with status 1 even
    # after a successful replay (the response itself is authoritative).  Keep
    # product errors visible, but normalize that observed process behaviour at
    # the benchmark adapter boundary so loader and runner exit statuses mean
    # query success rather than Erlang VM shutdown behaviour.
    assert completed is not None
    semantic_returncode = completed.returncode
    if completed.stdout.lstrip().startswith("Replaying ") and not has_query_error(completed.stdout, completed.stderr):
        semantic_returncode = 0
    return RiakShellExecution(command, semantic_returncode, completed.stdout, completed.stderr)


def has_query_error(stdout: str, stderr: str) -> bool:
    return bool(ERROR_LINE.search(stdout) or ERROR_LINE.search(stderr))


def parse_ascii_table(stdout: str) -> tuple[list[str], list[list[str]]]:
    """Parse the single result table emitted by ``riak-shell`` into cells.

    Riak shell formats query results as a bordered ASCII table.  We intentionally
    reject output without exactly one header row: treating a prompt or a success
    acknowledgement as query data would hide an execution/protocol failure.
    """
    rows: list[list[str]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        prompt_index = line.find(">")
        if prompt_index >= 0 and "|" in line[prompt_index + 1 :]:
            line = line[prompt_index + 1 :].strip()
        if not ASCII_TABLE_LINE.match(line):
            continue
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if cells:
            rows.append(cells)
    if not rows:
        raise ValueError("Riak shell returned no ASCII result table")
    header = rows[0]
    if not all(header) or any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("Riak shell returned a malformed ASCII result table")
    return header, rows[1:]


def ascii_table_to_csv(stdout: str) -> str:
    header, rows = parse_ascii_table(stdout)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(["" if value.upper() == "NULL" else value for value in row])
    return output.getvalue()
