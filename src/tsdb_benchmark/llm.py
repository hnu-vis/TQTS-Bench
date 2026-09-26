from __future__ import annotations

import json
import os
import re
import time
import http.client
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

from .config import DatabaseConfig, QAItem


class QueryGenerator(Protocol):
    def generate(self, database: DatabaseConfig, qa: QAItem) -> str:
        """Return a query for a natural-language question."""


DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"
DEFAULT_MAX_MODEL_CONTEXT_BYTES = 4_000_000


SYSTEM_PROMPT = (
    "You convert natural-language questions into executable time-series database queries. "
    "The supplied schema may be either complete or a deterministic lexical excerpt of a larger static "
    "schema. Omitted objects, fields, and enum items are not evidence that they do not exist; an enum list "
    "is complete only when it explicitly says so. "
    "You may use identifiers and literal values stated in the question. For identifiers and values not "
    "stated in the question, use only measurement names, tag names, field names, table names, bucket names, "
    "and known values from the provided local schema, if any. "
    "Return only the query. Do not explain it. "
    "Do not wrap the answer in Markdown unless unavoidable."
)


@dataclass(frozen=True)
class ModelSpec:
    """A provider model id and its report label, kept identical for compatibility."""

    model: str
    label: str
    channel_id: str | None = None
    api_key: str | None = field(default=None, repr=False, compare=False)


# These are aihubmix chat model ids. Both fields intentionally use the exact
# provider id so reports, filenames, and outbound requests identify models the
# same way. ``--models`` also accepts any other provider model id verbatim.
SUPPORTED_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("gpt-5.5", "gpt-5.5"),
    ModelSpec("gpt-5.4", "gpt-5.4"),
    ModelSpec("gpt-5.4-mini", "gpt-5.4-mini"),
    ModelSpec("claude-sonnet-4-7", "claude-sonnet-4-7"),
    ModelSpec("claude-opus-4-7", "claude-opus-4-7"),
    ModelSpec("claude-sonnet-4-6", "claude-sonnet-4-6"),
    ModelSpec("claude-opus-4-6", "claude-opus-4-6"),
    ModelSpec("gemini-3.5-flash", "gemini-3.5-flash"),
    ModelSpec("gemini-3.1-pro-preview", "gemini-3.1-pro-preview"),
    ModelSpec("qwen3.7-plus", "qwen3.7-plus"),
    ModelSpec("qwen3.6-plus", "qwen3.6-plus"),
    ModelSpec("deepseek-v4-pro", "deepseek-v4-pro"),
    ModelSpec("deepseek-v4-flash", "deepseek-v4-flash"),
    ModelSpec("glm-5.1", "glm-5.1"),
    ModelSpec("glm-5.2", "glm-5.2"),
)


MODEL_SELECTOR_ALIASES = {
    "gemini31pro": "gemini31propreview",
}


class ModelContextWindowError(ValueError):
    """The selected model context cannot fit the configured safety limit."""


def serialize_model_context(database: DatabaseConfig) -> str:
    """Serialize exactly model_context, without package, source, runner, or QA data."""
    prompt = database.model_context.get("prompt")
    if prompt is not None:
        import hashlib
        if not isinstance(prompt, dict) or prompt.get("format") != "bird-rdb-v1":
            raise ValueError("Unsupported explicit model context format")
        if database.query_language != "SQL" or database.runner.get("type") not in {"experiment_postgresql", "experiment_duckdb"}:
            raise ValueError("BIRD RDB context is restricted to relational experiment runners")
        schema_bytes = json.dumps(database.schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(schema_bytes).hexdigest() != prompt.get("schema_sha256"):
            raise ValueError("RDB schema changed or was pruned after its text was generated")
        text = prompt.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty RDB prompt text")
        return text
    return json.dumps(
        database.model_context,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def build_user_prompt(
    database: DatabaseConfig,
    qa: QAItem,
    *,
    max_model_context_bytes: int | None = None,
    serialized_model_context: str | None = None,
) -> str:
    context_text = (
        serialized_model_context
        if serialized_model_context is not None
        else serialize_model_context(database)
    )
    configured_limit = max_model_context_bytes
    if configured_limit is None:
        configured_limit = int(os.getenv("TSDB_BENCHMARK_MAX_MODEL_CONTEXT_BYTES", DEFAULT_MAX_MODEL_CONTEXT_BYTES))
    context_bytes = len(context_text.encode("utf-8"))
    if context_bytes > configured_limit:
        raise ModelContextWindowError(
            f"Selected model_context for {database.id} is {context_bytes} UTF-8 bytes, "
            f"exceeding the configured {configured_limit}-byte context budget"
        )
    return (
        "model_context:\n"
        + context_text
        + "\n\nQ:\n"
        + qa.question
        + "\n\nReturn one executable query and no explanation."
    )


def system_prompt_for_database(database: DatabaseConfig) -> str:
    if database.model_context.get("prompt", {}).get("format") == "bird-rdb-v1":
        return (
            "Translate the question into one read-only SQL query for the specified relational database dialect. "
            "Use the supplied existing tables, views, columns and data dictionary. "
            "DDL describes the database; do not execute DDL. Examples are not exhaustive unless explicitly marked complete. "
            "Use the fixed evaluation time and timezone for relative time expressions. "
            "Return only the executable SQL query, without Markdown fences or explanation."
        )
    return SYSTEM_PROMPT


def build_messages(
    database: DatabaseConfig,
    qa: QAItem,
    *,
    serialized_model_context: str | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt_for_database(database)},
        {
            "role": "user",
            "content": build_user_prompt(
                database,
                qa,
                serialized_model_context=serialized_model_context,
            ),
        },
    ]


def _post_json(
    base_url: str,
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
) -> tuple[str, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    url = base_url.rstrip("/") + endpoint
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "tsdb-nlq-benchmark/0.1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            content_type = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc
    return raw, content_type


def _extract_response_text(data: dict[str, Any], raw: str) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        try:
            content = choices[0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            content = None
        else:
            if isinstance(content, str):
                content = content.strip()
                if content:
                    return content
            elif isinstance(content, list):
                parts = []
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text)
                if parts:
                    return "".join(parts).strip()

    output_text = data.get("output_text")
    if isinstance(output_text, str):
        output_text = output_text.strip()
        if output_text:
            return output_text

    output = data.get("output")
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text)
            elif isinstance(content, str) and content.strip():
                parts.append(content)
        if parts:
            return "".join(parts).strip()

    snippet = raw[:500].replace("\n", " ")
    raise RuntimeError(f"Unexpected LLM response shape: {snippet}")


MAX_LLM_CHANNELS = 100
CHANNEL_PLACEHOLDER = "__UNCONFIGURED__"


def resolve_channel_selection(value: str) -> list[ModelSpec]:
    """Resolve enabled channels without modifying the process environment."""
    valid_ids = {str(i) for i in range(1, MAX_LLM_CHANNELS + 1)}
    ids = ([str(i) for i in range(1, MAX_LLM_CHANNELS + 1)]
           if value.strip().lower() == "all" else [v.strip() for v in value.split(",")])
    if not ids or any(v not in valid_ids for v in ids):
        raise ValueError(f"--channels must be 'all' or comma-separated channel numbers 1-{MAX_LLM_CHANNELS}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate channel numbers are not allowed")
    specs = []
    for channel in ids:
        suffix = "" if channel == "1" else "_" + channel
        model = os.getenv("OPENAI_MODEL" + suffix, CHANNEL_PLACEHOLDER).strip()
        key = os.getenv("OPENAI_API_KEY" + suffix, CHANNEL_PLACEHOLDER).strip()
        if any(not v or v == CHANNEL_PLACEHOLDER for v in (model, key)):
            continue
        specs.append(ModelSpec(model, model, channel_id=channel, api_key=key))
    if not specs:
        raise ValueError("No enabled channels selected: configure both OPENAI_MODEL and OPENAI_API_KEY "
                         "for at least one selected channel (replace __UNCONFIGURED__).")
    return specs


def resolve_model_selection(
    *,
    model: str | None,
    models: str | Iterable[str] | None,
    all_models: bool = False,
) -> list[ModelSpec]:
    """Resolve CLI model selectors into distinct provider model ids.

    ``--model`` remains the backward-compatible single-model escape hatch.
    ``--models`` accepts comma-separated supported aliases or arbitrary
    provider ids, while ``all`` expands only the maintained benchmark suite.
    """

    if all_models and (models or model):
        raise ValueError("--all-models cannot be combined with --model or --models.")
    if all_models:
        return list(SUPPORTED_MODELS)
    if models is not None:
        selectors = _split_model_selectors(models)
        if not selectors:
            raise ValueError("No model names specified.")
        if any(selector.casefold() == "all" for selector in selectors):
            if len(selectors) != 1:
                raise ValueError("'all' cannot be combined with individual model names.")
            return list(SUPPORTED_MODELS)
        return _deduplicate_model_specs(_model_spec_for(selector) for selector in selectors)
    if model:
        if model.strip().casefold() == "all":
            return list(SUPPORTED_MODELS)
        return [_model_spec_for(model)]
    return [_model_spec_for(os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL))]


def _split_model_selectors(models: str | Iterable[str]) -> list[str]:
    values = [models] if isinstance(models, str) else models
    selectors: list[str] = []
    for value in values:
        selectors.extend(item.strip() for item in str(value).split(",") if item.strip())
    return selectors


def _model_spec_for(selector: str) -> ModelSpec:
    selector = selector.strip()
    if not selector:
        raise ValueError("Model name cannot be empty.")
    normalized = _normalize_model_selector(selector)
    normalized = MODEL_SELECTOR_ALIASES.get(normalized, normalized)
    for spec in SUPPORTED_MODELS:
        if normalized in {_normalize_model_selector(spec.model), _normalize_model_selector(spec.label)}:
            return spec
    # Accept the spelling from older aihubmix model lists as well as the
    # provider's correctly spelled Claude model ids.
    normalized = normalized.replace("sonnect", "sonnet")
    for spec in SUPPORTED_MODELS:
        if normalized in {_normalize_model_selector(spec.model), _normalize_model_selector(spec.label)}:
            return spec
    return ModelSpec(model=selector.strip(), label=selector.strip())


def _normalize_model_selector(value: str) -> str:
    return "".join(char for char in value.casefold() if char.isalnum())


def _deduplicate_model_specs(specs: Iterable[ModelSpec]) -> list[ModelSpec]:
    seen: set[str] = set()
    result: list[ModelSpec] = []
    for spec in specs:
        key = spec.model.casefold()
        if key not in seen:
            seen.add(key)
            result.append(spec)
    return result


class GoldQueryGenerator:
    """Offline generator used to validate the execution/evaluation pipeline."""

    def generate(self, database: DatabaseConfig, qa: QAItem) -> str:
        return qa.gold_query


@dataclass
class OpenAIChatGenerator:
    base_url: str
    api_key: str
    model: str
    provider_name: str = "openai"
    provider_chain: str = "openai"
    timeout: int = 60
    max_retries: int = 2
    last_usage: dict[str, Any] | None = None

    def generate(self, database: DatabaseConfig, qa: QAItem) -> str:
        self.last_usage = None
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._generate_once(database, qa)
            except RuntimeError as exc:
                last_error = exc
                if attempt >= self.max_retries or not _retryable_error(str(exc)):
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(str(last_error))

    def _generate_once(self, database: DatabaseConfig, qa: QAItem, include_temperature: bool = True) -> str:
        payload = {
            "model": self.model,
            "messages": build_messages(database, qa),
            "stream": False,
        }
        if include_temperature:
            payload["temperature"] = 0
        try:
            raw, content_type = _post_json(self.base_url, "/chat/completions", self.api_key, payload, self.timeout)
        except RuntimeError as exc:
            detail = str(exc)
            if include_temperature and "temperature` is deprecated" in detail:
                return self._generate_once(database, qa, include_temperature=False)
            raise

        data = _parse_chat_response(raw, content_type)
        self.last_usage = _extract_usage(data)
        content = _extract_response_text(data, raw)
        return extract_query(content, query_language=database.query_language)


@dataclass
class OpenAIResponsesGenerator:
    base_url: str
    api_key: str
    model: str
    provider_name: str = "openai"
    provider_chain: str = "openai"
    timeout: int = 60
    max_retries: int = 2
    last_usage: dict[str, Any] | None = None

    def generate(self, database: DatabaseConfig, qa: QAItem) -> str:
        self.last_usage = None
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._generate_once(database, qa)
            except RuntimeError as exc:
                last_error = exc
                if attempt >= self.max_retries or not _retryable_error(str(exc)):
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(str(last_error))

    def _generate_once(self, database: DatabaseConfig, qa: QAItem, include_temperature: bool = True) -> str:
        payload = {
            "model": self.model,
            "instructions": system_prompt_for_database(database),
            "input": build_user_prompt(database, qa),
            "stream": False,
        }
        if include_temperature:
            payload["temperature"] = 0
        try:
            raw, content_type = _post_json(self.base_url, "/responses", self.api_key, payload, self.timeout)
        except RuntimeError as exc:
            detail = str(exc)
            if include_temperature and "temperature` is deprecated" in detail:
                return self._generate_once(database, qa, include_temperature=False)
            raise

        data = _parse_chat_response(raw, content_type)
        self.last_usage = _extract_usage(data)
        content = _extract_response_text(data, raw)
        return extract_query(content, query_language=database.query_language)


def make_generator(kind: str, base_url: str | None, api_key: str | None, model: str | None) -> QueryGenerator:
    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    resolved_kind = kind
    if kind == "auto":
        resolved_kind = "openai" if resolved_key else "mock-gold"
    if resolved_kind == "mock-gold":
        return GoldQueryGenerator()
    if resolved_kind != "openai":
        raise ValueError(f"Unsupported LLM mode: {kind}")
    if not resolved_key:
        raise ValueError("OPENAI_API_KEY is required when --llm openai is used.")
    timeout = int(os.getenv("TSDB_BENCHMARK_LLM_TIMEOUT", "90"))
    max_retries = int(os.getenv("TSDB_BENCHMARK_LLM_RETRIES", "0"))
    primary = OpenAIChatGenerator(
        base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://aihubmix.com/v1"),
        api_key=resolved_key,
        model=model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
        timeout=timeout,
        max_retries=max_retries,
    )
    return primary


def extract_query(text: str, *, query_language: str | None = None) -> str:
    """Remove whole-answer presentation wrappers, never query-internal quotes."""
    text = text.strip()
    while True:
        cleaned = _extract_query_once(text, query_language=query_language)
        if cleaned == text:
            return text
        text = cleaned


def _extract_query_once(text: str, *, query_language: str | None) -> str:
    text = text.strip()
    # A language tag belongs to the opening fence line. Requiring its newline
    # avoids consuming the first function/keyword in an unlabelled inline fence.
    fenced = re.search(r"```(?:[a-zA-Z0-9_+-]+[ \t]*\r?\n)?\s*(.*?)```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    prefixes = ["Query:", "SQL:", "Flux:", "PromQL:"]
    for prefix in prefixes:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()
            break
    # Only remove a complete Markdown code span around the model's answer.
    # Do not strip quotes globally: SQL identifiers and PromQL label strings
    # may legitimately contain backticks, single quotes, or double quotes.
    opening = re.match(r"`{1,2}(?!`)", text)
    if opening:
        delimiter = opening.group(0)
        width = len(delimiter)
        if text.endswith(delimiter) and len(text) > 2 * width:
            body = text[width:-width]
            same_delimiter = rf"(?<!`)`{{{width}}}(?!`)"
            candidate = body.strip()
            if len(candidate) > 2 and candidate.startswith("'") and candidate.endswith("'"):
                candidate = candidate[1:-1].strip()
            internal_quotes = _looks_like_quoted_query(candidate, query_language=query_language)
            if body.strip() and not body.startswith("`") and not body.endswith("`") and (not re.search(same_delimiter, body) or internal_quotes):
                text = body.strip()
    if len(text) > 2 and text.startswith("'") and text.endswith("'"):
        body = text[1:-1].strip()
        if _looks_like_quoted_query(body, query_language=query_language):
            text = body
    return text


def _looks_like_quoted_query(text: str, *, query_language: str | None) -> bool:
    # SQL/Flux may contain unescaped inner SQL string literals. Only the outer
    # presentation characters are removed; no global replace or unescaping.
    if re.match(r"(?is)^(?:select|with|explain|show|values|import|option)\s+", text):
        return True
    is_promql = (query_language or "").casefold() == "promql"
    metric = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
    if not (re.match(r"[a-zA-Z_][a-zA-Z0-9_]*\s*\(", text)
            or re.match(metric + r"\s*[\[{]", text)
            or text.startswith("{")
            or (is_promql and (re.fullmatch(metric, text)
                               or re.match(metric + r"\s+", text)
                               or re.match(r"[({+\-0-9]", text)))):
        return False
    # A quote between top-level expressions indicates separate string literals
    # ('up' == 'down'), not one quoted query. Preserve that input unchanged.
    stack: list[str] = []
    quote = None
    escaped = False
    pairs = {"(": ")", "[": "]", "{": "}"}
    for char in text:
        if quote:
            if escaped:
                escaped = False
            elif char == "\\" and quote != "`":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"`":
            if not stack:
                return False
            quote = char
        elif char in pairs:
            stack.append(pairs[char])
        elif char in ")]}":
            if not stack or stack.pop() != char:
                return False
    return quote is None and not stack


def _parse_chat_response(raw: str, content_type: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if raw.lstrip().startswith("data:"):
            content = _parse_sse_content(raw)
            if content:
                return {"choices": [{"message": {"content": content}}]}
            raise RuntimeError("LLM returned empty streamed response")
        snippet = raw[:500].replace("\n", " ")
        raise RuntimeError(f"LLM returned non-JSON response: content_type={content_type!r}, body={snippet!r}")


def _parse_sse_content(raw: str) -> str:
    parts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for choice in event.get("choices", []):
            message = choice.get("message") or {}
            delta = choice.get("delta") or {}
            text = message.get("content") or delta.get("content") or choice.get("text")
            if text:
                parts.append(text)
    return "".join(parts).strip()


def _retryable_error(message: str) -> bool:
    retryable_markers = [
        "LLM returned non-JSON response",
        "LLM returned empty streamed response",
        "LLM HTTP 500",
        "LLM HTTP 502",
        "LLM HTTP 503",
        "LLM HTTP 504",
        "LLM request failed",
        "timed out",
    ]
    return any(marker in message for marker in retryable_markers)


def _extract_usage(data: dict[str, Any]) -> dict[str, Any] | None:
    usage = data.get("usage")
    return dict(usage) if isinstance(usage, dict) else None
