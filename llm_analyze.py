"""Shared LiteLLM transport, response parsing, batching, and cache support."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
from litellm import completion, responses
from tqdm.auto import tqdm


PromptBuilder = Callable[[list[dict[str, Any]], str], list[dict[str, str]]]


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.requests += other.requests


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            print(
                f"Warning: ignoring invalid .env line {line_number}: missing '='.",
                file=sys.stderr,
            )
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = strip_env_value(value.strip())
        if not key:
            print(
                f"Warning: ignoring invalid .env line {line_number}: empty key.",
                file=sys.stderr,
            )
            continue
        os.environ[key] = value


def strip_env_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def read_llm_env() -> tuple[str | None, str | None, str, str | None, bool]:
    api_key = os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LITELLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    wire_api = os.getenv("LITELLM_WIRE_API", "chat_completions").strip().lower()
    reasoning_effort = os.getenv("LITELLM_REASONING_EFFORT")
    disable_storage = parse_env_bool(
        os.getenv("LITELLM_DISABLE_RESPONSE_STORAGE")
        or os.getenv("OPENAI_DISABLE_RESPONSE_STORAGE")
    )
    return api_key, base_url, wire_api, reasoning_effort, disable_storage


def parse_env_bool(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def build_litellm_kwargs(api_key: str | None, base_url: str | None) -> dict[str, str]:
    kwargs: dict[str, str] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["api_base"] = base_url
    return kwargs


def call_llm_json(
    model: str,
    messages: list[dict[str, str]],
    wire_api: str,
    reasoning_effort: str | None,
    disable_storage: bool,
    llm_kwargs: dict[str, str],
) -> tuple[str, TokenUsage]:
    if wire_api in {"responses", "response"}:
        return call_responses_api(
            model=model,
            messages=messages,
            reasoning_effort=reasoning_effort,
            disable_storage=disable_storage,
            llm_kwargs=llm_kwargs,
        )
    if wire_api in {"chat_completions", "chat-completions", "chat", "completion"}:
        return call_chat_completions_api(model=model, messages=messages, llm_kwargs=llm_kwargs)
    raise ValueError(
        "Unsupported LITELLM_WIRE_API value "
        f"{wire_api!r}. Use 'responses' or 'chat_completions'."
    )


def call_chat_completions_api(
    model: str,
    messages: list[dict[str, str]],
    llm_kwargs: dict[str, str],
) -> tuple[str, TokenUsage]:
    try:
        response = completion(
            model=model,
            messages=messages,
            temperature=1,
            response_format={"type": "json_object"},
            **llm_kwargs,
        )
    except Exception:
        response = completion(model=model, messages=messages, temperature=1, **llm_kwargs)
    return response["choices"][0]["message"]["content"], extract_token_usage(response)


def call_responses_api(
    model: str,
    messages: list[dict[str, str]],
    reasoning_effort: str | None,
    disable_storage: bool,
    llm_kwargs: dict[str, str],
) -> tuple[str, TokenUsage]:
    if len(messages) != 2:
        raise ValueError("The Responses API adapter expects one system and one user message.")
    system_message, user_message = messages
    response_kwargs: dict[str, Any] = {
        "model": model,
        "instructions": system_message["content"],
        "input": user_message["content"],
        "temperature": 1,
        "text": {"format": {"type": "json_object"}},
        "store": not disable_storage,
        **llm_kwargs,
    }
    if reasoning_effort:
        response_kwargs["reasoning"] = {"effort": reasoning_effort}

    response = responses(**response_kwargs)
    content = getattr(response, "output_text", None)
    if content:
        return content, extract_token_usage(response)
    if hasattr(response, "model_dump"):
        dumped = response.model_dump()
    else:
        dumped = response
    raise ValueError(f"Responses API returned no output_text: {dumped}")


def analyze_papers(
    papers: Sequence[dict[str, Any]],
    *,
    model: str,
    prompt_builder: PromptBuilder,
    result_fields: Sequence[str],
    profile: str,
    batch_size: int,
    label_language: str,
    api_key: str | None,
    base_url: str | None,
    wire_api: str,
    reasoning_effort: str | None,
    disable_storage: bool,
    cache_path: Path,
    cache_enabled: bool,
    sleep_seconds: float,
) -> tuple[list[dict[str, Any]], TokenUsage]:
    """Analyze paper records with a caller-supplied prompt and result schema.

    The prompt builder and required result fields are conference-specific. The
    returned records retain all input metadata and add the requested labels.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    cache = load_analysis_cache(cache_path, cache_enabled)
    records = [dict(paper) for paper in papers]
    identities = [
        analysis_cache_key(
            record,
            profile=profile,
            model=model,
            label_language=label_language,
            result_fields=result_fields,
            prompt=prompt_builder([{**record, "id": 1}], label_language),
        )
        for record in records
    ]
    results_by_key: dict[str, dict[str, str]] = {}
    pending: list[tuple[str, dict[str, Any]]] = []

    for cache_key, record in zip(identities, records):
        cached = cache.get(cache_key)
        if cached and all(str(cached.get(field, "")).strip() for field in result_fields):
            results_by_key[cache_key] = {
                field: normalize_label(str(cached[field])) for field in result_fields
            }
        else:
            pending.append((cache_key, record))

    total_batches = (len(pending) + batch_size - 1) // batch_size
    token_usage = TokenUsage()
    llm_kwargs = build_litellm_kwargs(api_key, base_url)

    with tqdm(
        total=len(records),
        initial=len(records) - len(pending),
        desc=f"LLM analysis [{profile}]",
        unit="paper",
        dynamic_ncols=True,
    ) as progress:
        for batch_index, start in enumerate(range(0, len(pending), batch_size), start=1):
            chunk = pending[start : start + batch_size]
            prompt_records = []
            for index, (_, record) in enumerate(chunk, start=1):
                prompt_record = dict(record)
                prompt_record["id"] = index
                prompt_records.append(prompt_record)

            progress.set_postfix(
                batch=f"{batch_index}/{total_batches}", model=model, refresh=False
            )
            messages = prompt_builder(prompt_records, label_language)
            parsed, usage = call_analysis_batch(
                messages=messages,
                result_fields=result_fields,
                model=model,
                wire_api=wire_api,
                reasoning_effort=reasoning_effort,
                disable_storage=disable_storage,
                llm_kwargs=llm_kwargs,
            )
            token_usage.add(usage)

            parsed_by_id = {
                item["id"]: item for item in parsed if isinstance(item.get("id"), int)
            }
            parsed_by_title = {
                normalize_title(str(item.get("title", ""))).casefold(): item for item in parsed
            }
            missing = 0
            for batch_id, (cache_key, record) in enumerate(chunk, start=1):
                title_key = normalize_title(str(record.get("title", ""))).casefold()
                item = parsed_by_id.get(batch_id) or parsed_by_title.get(title_key)
                if item is None:
                    labels = {field: "Uncategorized" for field in result_fields}
                    missing += 1
                else:
                    labels = {
                        field: normalize_label(str(item.get(field, "Uncategorized")))
                        for field in result_fields
                    }
                results_by_key[cache_key] = labels
                cache[cache_key] = labels

            if missing:
                tqdm.write(
                    f"Warning: LLM response omitted {missing} paper(s); marked them "
                    "Uncategorized.",
                    file=sys.stderr,
                )
            save_analysis_cache(cache_path, cache, cache_enabled)
            progress.update(len(chunk))
            if sleep_seconds > 0 and batch_index < total_batches:
                time.sleep(sleep_seconds)

    analyzed = []
    for record, cache_key in zip(records, identities):
        analyzed.append({**record, **results_by_key[cache_key]})
    return analyzed, token_usage


def call_analysis_batch(
    *,
    messages: list[dict[str, str]],
    result_fields: Sequence[str],
    model: str,
    wire_api: str,
    reasoning_effort: str | None,
    disable_storage: bool,
    llm_kwargs: dict[str, str],
    max_retries: int = 3,
) -> tuple[list[dict[str, Any]], TokenUsage]:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            content, usage = call_llm_json(
                model=model,
                messages=messages,
                wire_api=wire_api,
                reasoning_effort=reasoning_effort,
                disable_storage=disable_storage,
                llm_kwargs=llm_kwargs,
            )
            return parse_analysis_json(content, result_fields), usage
        except Exception as exc:  # LiteLLM and provider errors vary by backend.
            last_error = exc
            if attempt < max_retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Failed to analyze batch after {max_retries} attempts.") from last_error


def parse_analysis_json(content: str, result_fields: Sequence[str]) -> list[dict[str, Any]]:
    raw = strip_markdown_fence(content)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        payload = json.loads(raw[start : end + 1])

    if not isinstance(payload, dict) or not isinstance(payload.get("papers"), list):
        raise ValueError("LLM response JSON must contain a 'papers' list.")

    parsed: list[dict[str, Any]] = []
    for paper in payload["papers"]:
        if not isinstance(paper, dict):
            continue
        title = normalize_title(str(paper.get("title", "")))
        labels = {field: str(paper.get(field, "")).strip() for field in result_fields}
        if not title or any(not value for value in labels.values()):
            continue
        item: dict[str, Any] = {
            "title": title,
            **{field: normalize_label(value) for field, value in labels.items()},
        }
        paper_id = parse_optional_int(paper.get("id"))
        if paper_id is not None:
            item["id"] = paper_id
        parsed.append(item)
    return parsed


def strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_optional_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title).strip()


def normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label).strip() or "Uncategorized"


def analysis_cache_key(
    record: dict[str, Any],
    *,
    profile: str,
    model: str,
    label_language: str,
    result_fields: Sequence[str],
    prompt: list[dict[str, str]],
) -> str:
    identity = {
        "profile": profile,
        "model": model,
        "label_language": label_language,
        "result_fields": list(result_fields),
        "prompt": prompt,
        "title": normalize_title(str(record.get("title", ""))),
        "abstract": normalize_title(str(record.get("abstract", ""))),
        "category": normalize_title(str(record.get("category", ""))),
    }
    raw = json.dumps(identity, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_analysis_cache(path: Path, enabled: bool) -> dict[str, dict[str, str]]:
    if not enabled or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"Warning: cache file {path} is invalid JSON; ignoring it.", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): {str(field): str(value) for field, value in labels.items()}
        for key, labels in data.items()
        if isinstance(labels, dict)
    }


def save_analysis_cache(
    path: Path,
    cache: dict[str, dict[str, str]],
    enabled: bool,
) -> None:
    if not enabled:
        return
    path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_paper_records(path: Path) -> list[dict[str, Any]]:
    """Load paper records from JSON or XLSX with case-insensitive column names."""
    if not path.exists():
        raise FileNotFoundError(f"Paper input file not found: {path}")

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("papers")
        if not isinstance(payload, list):
            raise ValueError("JSON input must be a list or an object containing a 'papers' list.")
        records = [dict(item) for item in payload if isinstance(item, dict)]
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
        records = []
        for row in frame.to_dict(orient="records"):
            records.append({normalize_column_name(str(key)): value for key, value in row.items()})
    else:
        raise ValueError("Paper input must be a .json, .xlsx, or .xls file.")

    normalized = []
    for record in records:
        item = {normalize_column_name(str(key)): value for key, value in record.items()}
        title = normalize_title(str(item.get("title", "")))
        if not title:
            continue
        item["title"] = title
        item["abstract"] = "" if pd.isna(item.get("abstract")) else str(item.get("abstract", ""))
        if "category" in item and pd.isna(item["category"]):
            item["category"] = ""
        if "average_score" in item and pd.isna(item["average_score"]):
            item["average_score"] = ""
        normalized.append(item)
    if not normalized:
        raise ValueError(f"No paper records with titles found in {path}.")
    return normalized


def normalize_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().casefold()).strip("_")


def extract_token_usage(response: Any) -> TokenUsage:
    usage = get_usage_payload(response)
    if not usage:
        return TokenUsage(requests=1)
    input_tokens = get_first_int(usage, "input_tokens", "prompt_tokens")
    output_tokens = get_first_int(usage, "output_tokens", "completion_tokens")
    total_tokens = get_first_int(usage, "total_tokens") or input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        requests=1,
    )


def get_usage_payload(response: Any) -> Any:
    if isinstance(response, dict):
        return response.get("usage")
    usage = getattr(response, "usage", None)
    if usage is not None:
        return usage
    if hasattr(response, "get"):
        try:
            return response.get("usage")
        except Exception:
            return None
    return None


def get_first_int(payload: Any, *keys: str) -> int:
    for key in keys:
        value = get_payload_value(payload, key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def get_payload_value(payload: Any, key: str) -> Any:
    if isinstance(payload, dict):
        return payload.get(key)
    return getattr(payload, key, None)


def print_token_usage(token_usage: TokenUsage) -> None:
    print(
        "LLM token usage for this run: "
        f"requests={token_usage.requests}, "
        f"input_tokens={token_usage.input_tokens}, "
        f"output_tokens={token_usage.output_tokens}, "
        f"total_tokens={token_usage.total_tokens}"
    )
