from __future__ import annotations

import argparse
import copy
import functools
import json
import re
import time
import threading
import os
import hashlib
import tempfile
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from .config import DatabaseConfig, QAItem, load_benchmark, parse_database_filter, repo_path
from .llm import ModelSpec, make_generator, resolve_channel_selection, resolve_model_selection, serialize_model_context
from .results import MatchPolicy, compare_outputs, normalize_output
from .runners import QueryExecution, QueryRunner
from .resource_guard import ResourceLimitExceeded
from .execution_allowances import runner_for_question
from .gold_cache import CachedGold, GoldCacheError, GoldResultCache
from .schema_linking import (
    DEFAULT_FIELD_TOP_K,
    DEFAULT_FULL_SCHEMA_MAX_BYTES,
    DEFAULT_HEADER_TOP_K,
    DEFAULT_VALUE_TOP_K,
    SchemaSelectionConfig,
    SchemaSelector,
    database_with_selected_schema,
)


print = functools.partial(print, flush=True)


@dataclass
class EvaluationRecord:
    qa_id: str
    database_id: str
    query_language: str
    question: str
    generated_query: str
    gold_query: str
    match_policy: dict[str, Any]
    passed: bool
    stage: str
    detail: str
    evaluation_time: str | None = None
    executed_gold_query: str | None = None
    executed_generated_query: str | None = None
    temporal_binding: str | None = None
    gold_returncode: int | None = None
    generated_returncode: int | None = None
    gold_stdout: str | None = None
    generated_stdout: str | None = None
    gold_stderr: str | None = None
    generated_stderr: str | None = None
    llm_usage: dict[str, Any] | None = None
    model_context_input: dict[str, Any] | None = None
    gold_source: str = "live"
    gold_cache: dict[str, Any] | None = None


DEFAULT_REPORT_DIR = "benchmark/reports"
LATEST_REPORT_NAME = "latest.json"
DEFAULT_PROGRESS_INTERVAL = 30.0


def resolve_output_path(output_arg: str | None, now: datetime | None = None):
    local_now = now.astimezone() if now else datetime.now().astimezone()
    timestamp = f"{local_now:%Y%m%d-%H%M%S}"
    if output_arg:
        output = repo_path(output_arg)
        if output.suffix:
            output = output.with_name(f"{timestamp}-{output.stem}{output.suffix}")
        else:
            output = output.with_name(f"{timestamp}-{output.name}.json")
        return output, False
    filename = f"{timestamp}-eval.json"
    return repo_path(f"{DEFAULT_REPORT_DIR}/{filename}"), True


def resolve_multi_output_paths(
    output_arg: str | None,
    model_specs: list[ModelSpec],
    now: datetime | None = None,
):
    local_now = now.astimezone() if now else datetime.now().astimezone()
    if output_arg:
        index_output, refresh_latest = resolve_output_path(output_arg, now=local_now)
    else:
        timestamp = f"{local_now:%Y%m%d-%H%M%S}"
        index_output = repo_path(f"{DEFAULT_REPORT_DIR}/{timestamp}-multi-eval.json")
        refresh_latest = True

    used_names: set[str] = set()
    model_outputs = []
    for model_spec in model_specs:
        stem = _safe_model_filename(model_spec.model)
        if model_spec.channel_id:
            stem = f"channel-{model_spec.channel_id}-{stem}"
        candidate = stem
        suffix = 2
        while candidate in used_names:
            candidate = f"{stem}-{suffix}"
            suffix += 1
        used_names.add(candidate)
        model_outputs.append(index_output.with_name(f"{index_output.stem}-{candidate}{index_output.suffix}"))
    return index_output, refresh_latest, model_outputs


def _safe_model_filename(model: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip(".-")
    return sanitized or "model"


def run_evaluation(args: argparse.Namespace) -> dict:
    channels = getattr(args, "channels", None)
    if channels:
        if args.model or getattr(args, "models", None) or getattr(args, "all_models", False) or args.api_key:
            raise ValueError("--channels cannot be combined with model selectors or --api-key")
        if args.llm == "mock-gold":
            raise ValueError("--channels requires real LLM evaluation")
        model_specs = resolve_channel_selection(channels)
        return _run_channel_evaluation(args, model_specs)
    model_specs = resolve_model_selection(
        model=args.model,
        models=getattr(args, "models", None),
        all_models=getattr(args, "all_models", False),
    )
    if len(model_specs) == 1:
        return _run_single_evaluation(args, model_specs[0])
    return _run_multi_model_evaluation(args, model_specs)


def _run_single_evaluation(
    args: argparse.Namespace,
    model_spec: ModelSpec,
    output_override=None,
    refresh_latest_override: bool | None = None,
) -> dict:
    databases, all_qa_items = load_benchmark(args.registry)
    selected = parse_database_filter(args.db, databases)
    qa_items = [qa for qa in all_qa_items if qa.database_id in selected]
    if args.qa_ids:
        requested_ids = {item.strip() for item in args.qa_ids.split(",") if item.strip()}
        if not requested_ids:
            raise ValueError("No QA IDs specified.")
        available_ids = {qa.id for qa in qa_items}
        unknown_ids = sorted(requested_ids - available_ids)
        if unknown_ids:
            raise ValueError("Unknown QA ID(s) for selected database(s): " + ", ".join(unknown_ids))
        qa_items = [qa for qa in qa_items if qa.id in requested_ids]
    if args.limit:
        qa_items = qa_items[: args.limit]
    if not qa_items:
        raise ValueError("No QA items selected.")

    cache_dir = getattr(args, "gold_cache_dir", None)
    gold_cache = GoldResultCache(cache_dir) if cache_dir is not None else None
    if gold_cache is not None:
        gold_cache.validate_selection(databases, qa_items)
        print(f"gold cache validated: {len(qa_items)} QA item(s); gold queries will not execute")

    generator = make_generator(args.llm, args.base_url, model_spec.api_key or args.api_key, model_spec.model)
    schema_selector = SchemaSelector(schema_selection_config_from_args(args))
    runners = {db_id: QueryRunner(db, timeout=args.timeout) for db_id, db in databases.items() if db_id in selected}
    report_started_at = datetime.now().astimezone()
    if output_override is None:
        output, refresh_latest = resolve_output_path(args.output, now=report_started_at)
    else:
        output = output_override
        refresh_latest = bool(refresh_latest_override)
    output.parent.mkdir(parents=True, exist_ok=True)
    latest_output = output.parent / LATEST_REPORT_NAME if refresh_latest else None

    records: list[EvaluationRecord] = []
    total_items = len(qa_items)
    print(f"evaluating {total_items} QA item(s) across {len(selected)} database(s)")
    evaluation_started_at = time.monotonic()
    stopped_fail_fast = False
    try:
        for index, qa in enumerate(qa_items, start=1):
            database = databases[qa.database_id]
            item_started_at = time.monotonic()
            print(f"[{index}/{total_items}] start {qa.id} {qa.database_id}")
            with ProgressHeartbeat(
                interval=max(1.0, args.progress_interval),
                message=lambda: (
                    f"[{index}/{total_items}] running {qa.id} {qa.database_id} "
                    f"elapsed={format_duration(time.monotonic() - item_started_at)}"
                ),
            ):
                record = evaluate_one(
                    database,
                    qa,
                    generator,
                    runners[qa.database_id],
                    schema_selector=schema_selector,
                    include_outputs=args.include_outputs,
                    gold_cache=gold_cache,
                )
            records.append(record)
            checkpoint_report = build_report(
                args=args,
                generator=generator,
                model_spec=model_spec,
                selected=selected,
                records=records,
                planned_total=total_items,
                started_at=report_started_at,
                status="running",
            )
            write_report(checkpoint_report, output, latest_output)
            status = "PASS" if record.passed else "FAIL"
            elapsed = time.monotonic() - item_started_at
            overall_elapsed = time.monotonic() - evaluation_started_at
            pct = 100.0 * index / total_items
            print(
                f"[{index}/{total_items} {pct:.1f}%] {status} {record.qa_id} {record.database_id} "
                f"elapsed={format_duration(elapsed)} total_elapsed={format_duration(overall_elapsed)}: {record.detail}"
            )
            print(f"+ checkpoint report={output} completed={len(records)}/{total_items}")
            if not record.passed and args.fail_fast:
                stopped_fail_fast = True
                break
            if args.item_delay > 0:
                time.sleep(args.item_delay)
    except KeyboardInterrupt:
        if records:
            interrupted_report = build_report(
                args=args,
                generator=generator,
                model_spec=model_spec,
                selected=selected,
                records=records,
                planned_total=total_items,
                started_at=report_started_at,
                status="interrupted",
            )
            write_report(interrupted_report, output, latest_output)
            print(f"+ checkpoint report={output} status=interrupted completed={len(records)}/{total_items}")
        raise
    except Exception:
        if records:
            error_report = build_report(
                args=args,
                generator=generator,
                model_spec=model_spec,
                selected=selected,
                records=records,
                planned_total=total_items,
                started_at=report_started_at,
                status="error",
            )
            write_report(error_report, output, latest_output)
            print(f"+ checkpoint report={output} status=error completed={len(records)}/{total_items}")
        raise

    final_status = "stopped_fail_fast" if stopped_fail_fast else "complete"
    report = build_report(
        args=args,
        generator=generator,
        model_spec=model_spec,
        selected=selected,
        records=records,
        planned_total=total_items,
        started_at=report_started_at,
        status=final_status,
    )
    write_report(report, output, latest_output)
    print(f"accuracy={report['accuracy']:.4f} passed={report['passed']}/{report['total']} report={output}")
    if latest_output:
        print(f"latest_report={latest_output}")
    print_summary(report["summary"])
    return report


def _run_multi_model_evaluation(args: argparse.Namespace, model_specs: list[ModelSpec]) -> dict:
    started_at = datetime.now().astimezone()
    index_output, refresh_latest, model_outputs = resolve_multi_output_paths(args.output, model_specs, now=started_at)
    index_output.parent.mkdir(parents=True, exist_ok=True)
    model_runs: list[dict[str, Any]] = []

    print(f"evaluating {len(model_specs)} model(s) sequentially")
    for index, (model_spec, model_output) in enumerate(zip(model_specs, model_outputs), start=1):
        model_args = copy.copy(args)
        model_args.model = model_spec.model
        model_args.models = None
        model_args.all_models = False
        print(f"=== model [{index}/{len(model_specs)}] {model_spec.label} ({model_spec.model}) ===")
        try:
            report = _run_single_evaluation(
                model_args,
                model_spec,
                output_override=model_output,
                refresh_latest_override=False,
            )
        except KeyboardInterrupt:
            aggregate = build_multi_model_report(args=args, model_runs=model_runs, started_at=started_at, status="interrupted")
            write_report(aggregate, index_output, index_output.parent / LATEST_REPORT_NAME if refresh_latest else None)
            raise
        except Exception as exc:
            model_runs.append(
                {
                    "label": model_spec.label,
                    "model": model_spec.model,
                    "status": "error",
                    "report": str(model_output) if model_output.exists() else None,
                    "error": str(exc),
                    "total": 0,
                    "passed": 0,
                    "accuracy": 0.0,
                    "llm_usage_summary": {"requests_with_usage": 0, "totals": {}},
                }
            )
            print(f"model_error={model_spec.model}: {exc}")
        else:
            model_runs.append(
                {
                    "label": model_spec.label,
                    "model": model_spec.model,
                    "status": report["status"],
                    "report": str(model_output),
                    "total": report["total"],
                    "passed": report["passed"],
                    "accuracy": report["accuracy"],
                    "llm_usage_summary": report["llm_usage_summary"],
                }
            )
        aggregate = build_multi_model_report(args=args, model_runs=model_runs, started_at=started_at, status="running")
        write_report(aggregate, index_output, index_output.parent / LATEST_REPORT_NAME if refresh_latest else None)

    final_status = "complete_with_errors" if any(run["status"] == "error" for run in model_runs) else "complete"
    aggregate = build_multi_model_report(args=args, model_runs=model_runs, started_at=started_at, status=final_status)
    write_report(aggregate, index_output, index_output.parent / LATEST_REPORT_NAME if refresh_latest else None)
    print(f"multi_model_report={index_output}")
    print_multi_model_summary(aggregate["summary"])
    return aggregate


def _run_channel_evaluation(args: argparse.Namespace, specs: list[ModelSpec]) -> dict:
    started = datetime.now().astimezone()
    index_path, refresh_latest, outputs = resolve_multi_output_paths(args.output, specs, now=started)
    # Distinct experiments, including separately launched single channels, never share reports.
    run_suffix = started.strftime("%f") + "-" + os.urandom(4).hex()
    index_path = index_path.with_name(f"{index_path.stem}-{run_suffix}{index_path.suffix}")
    outputs = [p.with_name(f"{p.stem}-{run_suffix}{p.suffix}") for p in outputs]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    runs = {}

    def run_channel(spec, output):
        local_args = copy.copy(args)
        local_args.llm = "openai"
        try:
            report = _run_single_evaluation(local_args, spec, output_override=output, refresh_latest_override=False)
            return {"channel_id": spec.channel_id, "label": spec.label, "model": spec.model,
                    "report": str(output), **{k: report[k] for k in ("status", "total", "passed", "accuracy", "llm_usage_summary")}}
        except Exception as exc:
            return {"channel_id": spec.channel_id, "label": spec.label, "model": spec.model,
                    "report": str(output) if output.exists() else None, "status": "error", "error": str(exc),
                    "total": 0, "passed": 0, "accuracy": 0.0,
                    "llm_usage_summary": {"requests_with_usage": 0, "totals": {}}}

    print(f"evaluating {len(specs)} independent channel(s) in parallel; TSDB execution remains serial")
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futures = {pool.submit(run_channel, spec, output): spec for spec, output in zip(specs, outputs)}
        for future in as_completed(futures):
            spec = futures[future]
            runs[spec.channel_id] = future.result()
            ordered = [runs[s.channel_id] for s in specs if s.channel_id in runs]
            status = "running" if len(runs) < len(specs) else ("complete_with_errors" if any(r["status"] == "error" for r in ordered) else "complete")
            aggregate = build_multi_model_report(args=args, model_runs=ordered, started_at=started, status=status)
            # No shared latest.json: independent experiments must not overwrite each other.
            write_report(aggregate, index_path)
    print(f"channel_report={index_path}")
    return aggregate


@contextmanager
def database_execution_lock(database: DatabaseConfig):
    """Serialize query pairs per engine, also across independent evaluator processes."""
    import fcntl
    engine = str(database.engine.get("name", database.id)).casefold()
    lock_dir = Path(tempfile.gettempdir()) / f"tsdb-benchmark-query-locks-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    lock_path = lock_dir / (hashlib.sha256(engine.encode()).hexdigest() + ".lock")
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def evaluate_one(
    database: DatabaseConfig,
    qa: QAItem,
    generator,
    runner: QueryRunner,
    schema_selector: SchemaSelector | None = None,
    include_outputs: bool = False,
    gold_cache: GoldResultCache | None = None,
) -> EvaluationRecord:
    cached_gold = None
    if gold_cache is not None:
        try:
            cached_gold = gold_cache.load(database, qa)
        except GoldCacheError as exc:
            return EvaluationRecord(
                qa_id=qa.id, database_id=qa.database_id, query_language=database.query_language,
                question=qa.question, generated_query="", gold_query=qa.gold_query,
                match_policy=qa.match_policy, passed=False, stage="gold_cache", detail=str(exc),
                evaluation_time=database.current_time, gold_source="cache",
            )
    record = _evaluate_one(database, qa, generator, runner, schema_selector, include_outputs, cached_gold)
    if cached_gold is not None:
        record.gold_source = "cache"
        record.gold_cache = cached_gold.provenance
        # The historical executed query is in provenance, not an execution in this run.
        record.executed_gold_query = None
    return record


def _evaluate_one(
    database: DatabaseConfig,
    qa: QAItem,
    generator,
    runner: QueryRunner,
    schema_selector: SchemaSelector | None = None,
    include_outputs: bool = False,
    cached_gold: CachedGold | None = None,
) -> EvaluationRecord:
    evaluation_time = database.current_time
    selector = schema_selector or SchemaSelector()
    try:
        selection = selector.select(database, qa.question)
        prompt_database = database_with_selected_schema(database, selection)
        context_metadata = selection.metadata()
        context_metadata["model_context_bytes"] = len(
            serialize_model_context(prompt_database).encode("utf-8")
        )
    except Exception as exc:
        return EvaluationRecord(
            qa_id=qa.id,
            database_id=qa.database_id,
            query_language=database.query_language,
            question=qa.question,
            generated_query="",
            gold_query=qa.gold_query,
            match_policy=qa.match_policy,
            passed=False,
            stage="schema",
            detail=str(exc),
            evaluation_time=evaluation_time,
        )
    try:
        generated_query = generator.generate(prompt_database, qa)
        llm_usage = getattr(generator, "last_usage", None)
    except Exception as exc:
        return EvaluationRecord(
            qa_id=qa.id,
            database_id=qa.database_id,
            query_language=database.query_language,
            question=qa.question,
            generated_query="",
            gold_query=qa.gold_query,
            match_policy=qa.match_policy,
            passed=False,
            stage="llm",
            detail=str(exc),
            evaluation_time=evaluation_time,
            llm_usage=getattr(generator, "last_usage", None),
            model_context_input=context_metadata,
        )

    with database_execution_lock(database):
        if cached_gold is not None:
            return _evaluate_generated(database, qa, runner, generated_query, llm_usage, context_metadata,
                                       include_outputs, cached_gold=cached_gold)
        return _evaluate_generated(database, qa, runner, generated_query, llm_usage, context_metadata, include_outputs)


def _evaluate_generated(database, qa, runner, generated_query, llm_usage, context_metadata, include_outputs,
                        *, cached_gold: CachedGold | None = None):
    evaluation_time = database.current_time
    runner = runner_for_question(runner, database.id, qa.id)
    gold = cached_gold.execution if cached_gold is not None else runner.execute(qa.gold_query, evaluation_time=evaluation_time)
    if not gold.ok:
        return _record_failure(
            database,
            qa,
            generated_query,
            gold,
            None,
            "gold_query",
            "gold query failed",
            include_outputs,
            llm_usage,
            context_metadata,
        )

    match_policy = MatchPolicy.from_dict(qa.match_policy)
    try:
        normalized_gold = normalize_output(gold.stdout, match_policy.profile)
    except ResourceLimitExceeded as exc:
        return _record_failure(database, qa, generated_query, gold, None,
                               "resource_limit", str(exc), include_outputs,
                               llm_usage, context_metadata)
    if (normalized_gold.structured and not normalized_gold.rows) or (
        not normalized_gold.structured and not normalized_gold.text.strip()
    ):
        return _record_failure(
            database,
            qa,
            generated_query,
            gold,
            None,
            "gold_empty",
            "gold query returned no rows",
            include_outputs,
            llm_usage,
            context_metadata,
        )

    generated = runner.execute(generated_query, evaluation_time=evaluation_time)
    if not generated.ok:
        return _record_failure(
            database,
            qa,
            generated_query,
            gold,
            generated,
            "generated_query",
            "generated query failed",
            include_outputs,
            llm_usage,
            context_metadata,
        )

    try:
        matched, detail = compare_outputs(gold.stdout, generated.stdout, match_policy)
    except ResourceLimitExceeded as exc:
        return _record_failure(database, qa, generated_query, gold, generated,
                               "resource_limit", str(exc), include_outputs,
                               llm_usage, context_metadata)
    return EvaluationRecord(
        qa_id=qa.id,
        database_id=qa.database_id,
        query_language=database.query_language,
        question=qa.question,
        generated_query=generated_query,
        gold_query=qa.gold_query,
        match_policy=qa.match_policy,
        passed=matched,
        stage="compare",
        detail=detail,
        evaluation_time=evaluation_time,
        executed_gold_query=gold.executed_query or qa.gold_query,
        executed_generated_query=generated.executed_query or generated_query,
        temporal_binding=gold.temporal_binding,
        gold_returncode=gold.returncode,
        generated_returncode=generated.returncode,
        gold_stdout=gold.stdout if include_outputs else None,
        generated_stdout=generated.stdout if include_outputs else None,
        gold_stderr=gold.stderr if include_outputs else None,
        generated_stderr=generated.stderr if include_outputs else None,
        llm_usage=llm_usage,
        model_context_input=context_metadata,
    )


def _record_failure(
    database: DatabaseConfig,
    qa: QAItem,
    generated_query: str,
    gold: QueryExecution,
    generated: QueryExecution | None,
    stage: str,
    detail: str,
    include_outputs: bool,
    llm_usage: dict[str, Any] | None,
    model_context_input: dict[str, Any] | None,
) -> EvaluationRecord:
    stderr = generated.stderr if generated else gold.stderr
    full_detail = detail if not stderr else f"{detail}: {stderr.strip()}"
    return EvaluationRecord(
        qa_id=qa.id,
        database_id=qa.database_id,
        query_language=database.query_language,
        question=qa.question,
        generated_query=generated_query,
        gold_query=qa.gold_query,
        match_policy=qa.match_policy,
        passed=False,
        stage=stage,
        detail=full_detail,
        evaluation_time=gold.evaluation_time or database.current_time,
        executed_gold_query=gold.executed_query or qa.gold_query,
        executed_generated_query=(generated.executed_query or generated_query) if generated else None,
        temporal_binding=gold.temporal_binding,
        gold_returncode=gold.returncode,
        generated_returncode=generated.returncode if generated else None,
        gold_stdout=gold.stdout if include_outputs else None,
        generated_stdout=generated.stdout if generated and include_outputs else None,
        gold_stderr=gold.stderr if include_outputs else None,
        generated_stderr=generated.stderr if generated and include_outputs else None,
        llm_usage=llm_usage,
        model_context_input=model_context_input,
    )


def build_report(
    *,
    args: argparse.Namespace,
    generator,
    model_spec: ModelSpec,
    selected: set[str],
    records: list[EvaluationRecord],
    planned_total: int,
    started_at: datetime,
    status: str,
) -> dict[str, Any]:
    passed = sum(1 for record in records if record.passed)
    summaries = summarize(records)
    completed = len(records)
    updated_at = datetime.now().astimezone()
    return {
        "created_at": started_at.astimezone(timezone.utc).isoformat(),
        "updated_at": updated_at.astimezone(timezone.utc).isoformat(),
        "status": status,
        "planned_total": planned_total,
        "completed": completed,
        "llm_mode": args.llm,
        "llm_provider_chain": getattr(generator, "provider_chain", None) or getattr(generator, "provider_name", None) or args.llm,
        "model": getattr(generator, "model", None) or model_spec.model,
        "model_label": model_spec.label,
        "channel_id": model_spec.channel_id,
        "registry": args.registry,
        "gold_cache_dir": getattr(args, "gold_cache_dir", None),
        "selected_databases": sorted(selected),
        "schema_input": schema_selection_config_from_args(args).as_dict(),
        "total": completed,
        "passed": passed,
        "accuracy": passed / completed if completed else 0.0,
        "llm_usage_summary": summarize_usage(records),
        "summary": summaries,
        "records": [asdict(record) for record in records],
    }


def build_multi_model_report(
    *,
    args: argparse.Namespace,
    model_runs: list[dict[str, Any]],
    started_at: datetime,
    status: str,
) -> dict[str, Any]:
    total = sum(int(run["total"]) for run in model_runs)
    passed = sum(int(run["passed"]) for run in model_runs)
    usage_totals: dict[str, float | int] = {}
    usage_requests = 0
    by_model: dict[str, dict[str, float | int | str]] = {}
    for run in model_runs:
        usage = run["llm_usage_summary"]
        usage_requests += int(usage["requests_with_usage"])
        for key, value in usage["totals"].items():
            if isinstance(value, (int, float)):
                usage_totals[key] = usage_totals.get(key, 0) + value
        by_model["channel-" + run["channel_id"] if run.get("channel_id") else run["model"]] = {
            "model": run["model"],
            "label": run["label"],
            "status": run["status"],
            "total": run["total"],
            "passed": run["passed"],
            "accuracy": run["accuracy"],
        }
    return {
        "created_at": started_at.astimezone(timezone.utc).isoformat(),
        "updated_at": datetime.now().astimezone(timezone.utc).isoformat(),
        "status": status,
        "llm_mode": args.llm,
        "models": model_runs,
        "registry": args.registry,
        "gold_cache_dir": getattr(args, "gold_cache_dir", None),
        "schema_input": schema_selection_config_from_args(args).as_dict(),
        "total": total,
        "passed": passed,
        "accuracy": passed / total if total else 0.0,
        "llm_usage_summary": {"requests_with_usage": usage_requests, "totals": usage_totals},
        "summary": {
            "overall": {"total": total, "passed": passed, "accuracy": passed / total if total else 0.0},
            "by_model": by_model,
        },
    }


def write_report(report: dict[str, Any], output, latest_output=None) -> None:
    for path in (output, latest_output):
        if path is None:
            continue
        tmp_path = path.with_name(path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        tmp_path.replace(path)


def write_text_atomic(path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def summarize(records: list[EvaluationRecord]) -> dict[str, Any]:
    return {
        "overall": _summary_row(records),
        "by_package": _group_summary(records, lambda record: record.database_id),
        "by_query_language": _group_summary(records, lambda record: record.query_language),
    }


def _group_summary(records: list[EvaluationRecord], key_func) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[EvaluationRecord]] = {}
    for record in records:
        groups.setdefault(str(key_func(record)), []).append(record)
    return {key: _summary_row(group) for key, group in sorted(groups.items())}


def _summary_row(records: list[EvaluationRecord]) -> dict[str, float | int]:
    total = len(records)
    passed = sum(1 for record in records if record.passed)
    return {
        "total": total,
        "passed": passed,
        "accuracy": passed / total if total else 0.0,
    }


def summarize_usage(records: list[EvaluationRecord]) -> dict[str, Any]:
    totals: dict[str, float | int] = {}
    requests = 0
    for record in records:
        if not record.llm_usage:
            continue
        requests += 1
        for key, value in record.llm_usage.items():
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + value
    return {
        "requests_with_usage": requests,
        "totals": totals,
    }


def print_summary(summary: dict[str, Any]) -> None:
    for name, rows in (("by_package", summary["by_package"]), ("by_query_language", summary["by_query_language"])):
        print(name + ":")
        for key, row in rows.items():
            print(f"  {key}: accuracy={row['accuracy']:.4f} passed={row['passed']}/{row['total']}")


def print_multi_model_summary(summary: dict[str, Any]) -> None:
    print("by_model:")
    for model, row in summary["by_model"].items():
        print(
            f"  {row['label']} ({model}): status={row['status']} "
            f"accuracy={row['accuracy']:.4f} passed={row['passed']}/{row['total']}"
        )


class ProgressHeartbeat:
    def __init__(self, interval: float, message):
        self.interval = interval
        self.message = message
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.2)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            print("+ progress " + self.message())


def format_duration(seconds: float) -> str:
    whole = int(seconds)
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def schema_selection_config_from_args(args: argparse.Namespace) -> SchemaSelectionConfig:
    return SchemaSelectionConfig(
        mode=getattr(args, "schema_mode", None),
        full_schema_max_bytes=getattr(
            args,
            "schema_full_max_bytes",
            DEFAULT_FULL_SCHEMA_MAX_BYTES,
        ),
        header_top_k=getattr(args, "schema_header_top_k", DEFAULT_HEADER_TOP_K),
        field_top_k=getattr(args, "schema_field_top_k", DEFAULT_FIELD_TOP_K),
        value_top_k=getattr(args, "schema_value_top_k", DEFAULT_VALUE_TOP_K),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Text-to-TSDB query generation accuracy.")
    parser.add_argument("--registry", default="benchmark/registry.json", help="Benchmark package registry JSON.")
    parser.add_argument("--db", default="all", help="Database ids to evaluate, comma-separated, or all.")
    parser.add_argument("--llm", default="auto", choices=["auto", "mock-gold", "openai"], help="LLM provider mode.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default=None, help="OpenAI-compatible API key. Prefer OPENAI_API_KEY.")
    parser.add_argument(
        "--schema-mode",
        choices=["none", "lexical", "full"],
        default=None,
        help=(
            "Schema input mode. If omitted, schemas at or below --schema-full-max-bytes use full; "
            "larger schemas use BM25 lexical selection."
        ),
    )
    parser.add_argument(
        "--schema-full-max-bytes",
        type=int,
        default=DEFAULT_FULL_SCHEMA_MAX_BYTES,
        help="Compact UTF-8 schema size allowed in automatic full mode (default: 500000).",
    )
    parser.add_argument(
        "--schema-header-top-k",
        type=int,
        default=DEFAULT_HEADER_TOP_K,
        help="Maximum number of physical schema objects selected in lexical mode.",
    )
    parser.add_argument(
        "--schema-field-top-k",
        type=int,
        default=DEFAULT_FIELD_TOP_K,
        help="Maximum number of BM25-ranked fields selected per physical object.",
    )
    parser.add_argument(
        "--schema-value-top-k",
        type=int,
        default=DEFAULT_VALUE_TOP_K,
        help="Maximum number of BM25-ranked enum values selected per physical object.",
    )
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--channels", default=None, help="Independent .env channels: 1-100 comma-separated, or all. Missing, blank or __UNCONFIGURED__ model/key disables a channel. LLM calls run in parallel; DB execution is serial per engine.")
    model_group.add_argument(
        "--model",
        default=None,
        help="One model name or provider id. Defaults to OPENAI_MODEL or gpt-5.4-mini.",
    )
    model_group.add_argument(
        "--models",
        action="append",
        default=None,
        help="Comma-separated model names/ids; repeatable. Use 'all' for the maintained model suite.",
    )
    model_group.add_argument(
        "--all-models",
        action="store_true",
        help="Evaluate every model in the maintained aihubmix model suite.",
    )
    parser.add_argument(
        "--qa-ids",
        default=None,
        help="Comma-separated QA IDs to evaluate after database filtering. Unknown IDs fail fast.",
    )
    parser.add_argument("--timeout", type=int, default=60, help="Per-query execution timeout in seconds.")
    parser.add_argument(
        "--gold-cache-dir", default=None,
        help="Persisted gold directory with manifest.json and four-field .json.gz entries. "
             "Require exact QA ID/Q/A and valid hashes; execute only predictions. Never fall back to live gold.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of QA items after filtering.")
    parser.add_argument(
        "--output",
        default=None,
        help="JSON report path. A YYYYMMDD-HHMMSS prefix is always added. Defaults to benchmark/reports/YYYYMMDD-HHMMSS-eval.json and refreshes benchmark/reports/latest.json.",
    )
    parser.add_argument("--include-outputs", action="store_true", help="Store raw query stdout/stderr in the report.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first failed item.")
    parser.add_argument("--item-delay", type=float, default=0.0, help="Delay between QA items in seconds.")
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=DEFAULT_PROGRESS_INTERVAL,
        help="Seconds between progress messages while an evaluation item is running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_evaluation(args)
    return 0 if report["status"] == "complete" and report["total"] > 0 and report["passed"] == report["total"] else 1
