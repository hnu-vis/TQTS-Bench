"""Validate read-only Druid SQL sources without rewriting the submitted SQL."""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope
from sqlglot.tokens import TokenType, Tokenizer


class _DruidTokenizer(Tokenizer):
    # Generic SQLGlot treats EXPLAIN's entire remainder as an opaque string.
    # Druid's PLAN FOR wrapper must retain normal tokenization for validation.
    KEYWORDS = {**Tokenizer.KEYWORDS, "EXPLAIN": TokenType.VAR}


class DruidSQLRejected(ValueError):
    """A statement cannot be verified as a package-scoped read-only query."""


@dataclass(frozen=True)
class ValidatedDruidSQL:
    statement: str
    physical_sources: tuple[str, ...]
    cte_names: tuple[str, ...]


def validate_druid_sql(query: str, datasource: str) -> ValidatedDruidSQL:
    """Resolve CTE references in their own scopes and check physical tables.

    SQLGlot's generic parser preserves Druid identifiers and accepts its scalar
    functions. It is used for source validation only; Druid remains responsible
    for SQL/function/planner compatibility. Unknown relation forms fail closed.
    """
    try:
        tokens = _DruidTokenizer().tokenize(query)
        if not tokens:
            raise DruidSQLRejected("Druid runner requires a read-only query")
        if tokens[0].text.upper() not in ("SELECT", "WITH", "EXPLAIN"):
            raise DruidSQLRejected("Druid runner only permits one read-only SELECT, WITH, or EXPLAIN statement")
        semicolons = [i for i, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON]
        if semicolons and semicolons != [len(tokens) - 1]:
            raise DruidSQLRejected("Druid runner permits exactly one statement")
        statement = query[:tokens[-1].start].rstrip() if semicolons else query.strip()
        if semicolons:
            tokens = tokens[:-1]
        if not tokens:
            raise DruidSQLRejected("Druid runner requires a read-only query")

        # EXPLAIN is a generic-parser Command. Parse its query, not an opaque
        # Command, so CTEs and all nested table references are still validated.
        sql = statement
        if tokens[0].text.upper() == "EXPLAIN":
            if [token.text.upper() for token in tokens[:3]] != ["EXPLAIN", "PLAN", "FOR"]:
                raise DruidSQLRejected("Druid runner only permits EXPLAIN PLAN FOR a read-only query")
            sql = query[tokens[2].end + 1:tokens[-1].end + 1]
        trees = sqlglot.parse(sql)
        if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.SetOperation, exp.Subquery)):
            raise DruidSQLRejected("Druid runner only permits one read-only SELECT, WITH, or EXPLAIN statement")
        tree = trees[0]
        forbidden = {
            "insert", "update", "delete", "create", "drop", "alter", "merge",
            "command", "into", "copy", "transaction", "grant", "revoke",
            "truncate", "set", "use", "commit", "rollback", "lock",
        }
        if any(node.key in forbidden for node in tree.walk()):
            raise DruidSQLRejected("Druid runner rejects mutation commands in read-only queries")

        physical_sources = set()
        resolved_tables = set()
        for scope in traverse_scope(tree):
            for node, source in scope.selected_sources.values():
                if isinstance(node, exp.Table):
                    resolved_tables.add(id(node))
                if isinstance(source, Scope):
                    # CTE/subquery definitions are visited independently by
                    # traverse_scope, including nested and unreferenced CTEs.
                    continue
                if not isinstance(source, exp.Table) or not isinstance(source.this, exp.Identifier):
                    raise DruidSQLRejected("Druid runner cannot verify this relation source")
                resolved_tables.add(id(source))
                name = source.name
                schema = source.db
                if source.catalog or schema not in ("", "druid") or name != datasource:
                    reference = ".".join(part for part in (source.catalog, schema, name) if part)
                    raise DruidSQLRejected(
                        f"Druid runner only permits reads from datasource {datasource!r}; got {reference!r}"
                    )
                physical_sources.add(name)
        if any(id(table) not in resolved_tables for table in tree.find_all(exp.Table)):
            raise DruidSQLRejected("Druid runner cannot resolve every relation source")
        if not physical_sources:
            raise DruidSQLRejected(f"Druid runner requires a read from datasource {datasource!r}")
        return ValidatedDruidSQL(
            statement=statement,
            physical_sources=tuple(sorted(physical_sources)),
            cte_names=tuple(sorted({cte.alias for cte in tree.find_all(exp.CTE)})),
        )
    except DruidSQLRejected:
        raise
    except (SqlglotError, ValueError, RecursionError) as exc:
        raise DruidSQLRejected(f"Druid runner source validation failed: {exc}") from exc
