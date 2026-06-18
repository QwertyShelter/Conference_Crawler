#!/usr/bin/env python3
"""Crawl CVPR accepted paper titles, classify them with an LLM, and export XLSX."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from tqdm import tqdm
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from litellm import completion
from litellm import responses
from selectolax.parser import HTMLParser


DEFAULT_TITLE_SELECTOR = "main table tbody tr td:nth-child(1)"
# DEFAULT_TITLE_SELECTOR = "body > div:nth-of-type(3) dl dt a"
DEFAULT_MODEL = "gpt-5.5"


@dataclass(frozen=True)
class PaperCategory:
    title: str
    direction: str
    category: str
    subdirection: str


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


def parse_args() -> argparse.Namespace:
    default_model = os.getenv("LITELLM_MODEL", DEFAULT_MODEL)
    parser = argparse.ArgumentParser(
        description=(
            "Crawl all paper titles from a CVPR accepted papers page, classify each "
            "paper into direction/category/subdirection labels with an LLM, and "
            "write summary/detail sheets to an XLSX file."
        )
    )
    parser.add_argument("url", nargs="?", help="CVPR accepted papers page URL.")
    parser.add_argument(
        "-url",
        "--url",
        dest="url_option",
        help="CVPR accepted papers page URL. Equivalent to positional url.",
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help="Only classify the first N papers. Useful for quick tests.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="cvpr_paper_topics.xlsx",
        help="Output XLSX path. Default: cvpr_paper_topics.xlsx",
    )
    parser.add_argument(
        "--model",
        default=default_model,
        help=(
            "LiteLLM model name. Can also be set with LITELLM_MODEL in .env. "
            f"Default: {default_model}"
        ),
    )
    parser.add_argument(
        "--title-selector",
        default=DEFAULT_TITLE_SELECTOR,
        help=(
            "CSS selector for paper title links. "
            f"Default: {DEFAULT_TITLE_SELECTOR!r}"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Number of paper titles per LLM request. Default: 20",
    )
    parser.add_argument(
        "--label-language",
        default="English",
        help="Language for direction/category/subdirection labels. Default: English",
    )
    parser.add_argument(
        "--cache",
        default=".cvpr_paper_topic_cache.json",
        help="JSON cache path for LLM classifications. Default: .cvpr_paper_topic_cache.json",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds. Default: 30",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help=(
            "Optional proxy URL, for example http://127.0.0.1:7890. "
            "When set, it is used for both page crawling and LLM HTTP requests."
        ),
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Use Playwright to render the page before extracting titles.",
    )
    parser.add_argument(
        "--render-wait",
        type=float,
        default=3.0,
        help="Extra seconds to wait after page load when --render is used. Default: 3",
    )
    parser.add_argument(
        "--min-titles",
        type=int,
        default=None,
        help="Warn if fewer than this many titles are extracted.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between LLM batches. Default: 0",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore and do not update the local classification cache.",
    )
    return parser.parse_args()


def get_url_arg(args: argparse.Namespace) -> str:
    url = args.url_option or args.url
    if not url:
        raise ValueError("URL is required. Pass it as positional url or with -url/--url.")
    return url


def apply_proxy_env(proxy: str | None) -> None:
    if not proxy:
        return
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[key] = proxy


def fetch_html(url: str, timeout: float, proxy: str | None) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        )
    }
    with httpx.Client(
        headers=headers,
        follow_redirects=True,
        timeout=timeout,
        proxy=proxy,
        trust_env=proxy is not None
    ) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.text


def fetch_rendered_html(
    url: str,
    timeout: float,
    proxy: str | None,
    wait_seconds: float,
    selector: str,
) -> str:
    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed. Install it with "
            "`pip install playwright` and `playwright install chromium`, "
            "or run without --render."
        ) from exc

    launch_kwargs: dict[str, Any] = {"headless": True}
    if proxy:
        launch_kwargs["proxy"] = {"server": proxy}

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**launch_kwargs)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=int(timeout * 1000))
        try:
            page.wait_for_selector(selector, timeout=int(timeout * 1000))
        except PlaywrightTimeoutError:
            pass
        if wait_seconds > 0:
            page.wait_for_timeout(int(wait_seconds * 1000))
        html = page.content()
        browser.close()
        return html


def normalize_title(title: str) -> str:
    title = re.sub(r"\s+", " ", title).strip()
    return title


def clean_title_cell_text(text: str) -> str:
    text = normalize_title(text)
    text = re.sub(r"^\s*(?:\d+|#\d+)\s*[\).:\-]?\s*", "", text)
    text = re.sub(r"\s+(?:Abstract|PDF|Supplementary|Poster|Video)\s*$", "", text)
    return normalize_title(text)


def extract_titles(html: str, selector: str) -> list[str]:
    tree = HTMLParser(html)
    titles: list[str] = []
    seen: set[str] = set()

    for node in tree.css(selector):
        title = extract_title_from_node(node)
        if not title or title in seen:
            continue
        seen.add(title)
        titles.append(title)

    return titles


def extract_title_from_node(node: Any) -> str:
    link = node.css_first("a")
    link_text = clean_title_cell_text(link.text()) if link else ""
    cell_text = clean_title_cell_text(node.text())
    return link_text or cell_text


def load_cache(path: Path, enabled: bool) -> dict[str, dict[str, str]]:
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
        str(title): {
            "direction": str(value.get("direction", "")).strip(),
            "category": str(value.get("category", "")).strip(),
            "subdirection": str(value.get("subdirection", "")).strip(),
        }
        for title, value in data.items()
        if isinstance(value, dict)
    }


def save_cache(path: Path, cache: dict[str, dict[str, str]], enabled: bool) -> None:
    if not enabled:
        return
    path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, raw_line in enumerate(lines, start=1):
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
        value = value[1:-1]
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
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def build_prompt(titles: list[str], label_language: str) -> list[dict[str, str]]:
    numbered_titles = "\n".join(
        f"{index}. {title}" for index, title in enumerate(titles, start=1)
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a senior computer vision researcher. Classify CVPR paper "
                "titles into concise, consistent research directions."
            ),
        },
        {
            "role": "user",
            "content": (
                "For each paper title below, infer three hierarchical labels:\n"
                "1. direction: the broad computer vision research direction, "
                "for example 3D Reconstruction, Object Detection, Semantic Segmentation, "
                "Video Understanding, Multimodal Learning, Generative Models, "
                "Robotics/Vision-Language-Action.\n"
                "2. category: a reusable, more specific task or technique family under "
                "the direction, for example 3DGS, NeRF, SLAM, Human Pose Estimation, "
                "Open-Vocabulary Detection, Diffusion Models, Vision-Language Models.\n"
                "3. subdirection: the concrete fine-grained topic under the category."
                "Rules:\n"
                f"- Use {label_language} labels.\n"
                "- Keep direction labels broad and reusable across many CVPR papers.\n"
                "- Keep category labels moderately coarse; avoid making every paper a unique category.\n"
                "- Keep subdirection labels specific, but still reusable for related papers.\n"
                "- Prefer established CV terminology over title-specific phrases.\n"
                "- Reuse the same label spelling for similar papers in this batch.\n"
                "- Do not invent paper titles or omit any input title.\n"
                "- Return JSON only, with this exact shape:\n"
                '{"papers":[{"id":1,"title":"...","direction":"...","category":"...","subdirection":"..."}]}\n\n'
                f"Paper titles:\n{numbered_titles}"
            ),
        },
    ]


def strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_llm_json(content: str) -> list[dict[str, str]]:
    raw = strip_markdown_fence(content)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        payload = json.loads(raw[start : end + 1])

    papers = payload.get("papers")
    if not isinstance(papers, list):
        raise ValueError("LLM response JSON must contain a 'papers' list.")

    parsed: list[dict[str, str]] = []
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        title = normalize_title(str(paper.get("title", "")))
        raw_direction = str(paper.get("direction", "")).strip()
        raw_category = str(paper.get("category", "")).strip()
        raw_subdirection = str(paper.get("subdirection", "")).strip()
        if title and raw_direction and raw_category and raw_subdirection:
            direction = normalize_label(raw_direction)
            category = normalize_label(raw_category)
            subdirection = normalize_label(raw_subdirection)
            paper_id = parse_optional_int(paper.get("id"))
            parsed_item = {
                "title": title,
                "direction": direction,
                "category": category,
                "subdirection": subdirection,
            }
            if paper_id is not None:
                parsed_item["id"] = paper_id
            parsed.append(parsed_item)
    return parsed


def parse_optional_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def normalize_label(label: str) -> str:
    label = re.sub(r"\s+", " ", label).strip()
    return label or "Uncategorized"


def classify_batch(
    titles: list[str],
    model: str,
    label_language: str,
    api_key: str | None,
    base_url: str | None,
    wire_api: str,
    reasoning_effort: str | None,
    disable_storage: bool,
    max_retries: int = 3,
) -> tuple[list[PaperCategory], TokenUsage]:
    messages = build_prompt(titles, label_language=label_language)
    last_error: Exception | None = None
    llm_kwargs = build_litellm_kwargs(api_key=api_key, base_url=base_url)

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
            parsed = parse_llm_json(content)
            return align_results_to_titles(titles, parsed), usage
        except Exception as exc:  # LiteLLM/provider errors vary by backend.
            last_error = exc
            if attempt < max_retries:
                time.sleep(2**attempt)

    raise RuntimeError(f"Failed to classify batch after {max_retries} attempts.") from last_error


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
        response = completion(
            model=model,
            messages=messages,
            temperature=1,
            **llm_kwargs,
        )
    return response["choices"][0]["message"]["content"], extract_token_usage(response)


def call_responses_api(
    model: str,
    messages: list[dict[str, str]],
    reasoning_effort: str | None,
    disable_storage: bool,
    llm_kwargs: dict[str, str],
) -> tuple[str, TokenUsage]:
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


def extract_token_usage(response: Any) -> TokenUsage:
    usage = get_usage_payload(response)
    if not usage:
        return TokenUsage(requests=1)

    input_tokens = get_first_int(
        usage,
        "input_tokens",
        "prompt_tokens",
    )
    output_tokens = get_first_int(
        usage,
        "output_tokens",
        "completion_tokens",
    )
    total_tokens = get_first_int(usage, "total_tokens")
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens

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


def build_litellm_kwargs(api_key: str | None, base_url: str | None) -> dict[str, str]:
    kwargs: dict[str, str] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["api_base"] = base_url
    return kwargs


def align_results_to_titles(
    requested_titles: list[str],
    parsed: list[dict[str, str]],
) -> list[PaperCategory]:
    by_id = {
        int(item["id"]): item
        for item in parsed
        if "id" in item and isinstance(item["id"], int)
    }
    by_title = {item["title"]: item for item in parsed}
    categories: list[PaperCategory] = []
    missing_titles: list[str] = []

    for index, title in enumerate(requested_titles, start=1):
        item = by_id.get(index) or by_title.get(title)
        if item is None:
            missing_titles.append(title)
            categories.append(
                PaperCategory(
                    title=title,
                    direction="Uncategorized",
                    category="Uncategorized",
                    subdirection="Uncategorized",
                )
            )
        else:
            categories.append(
                PaperCategory(
                    title=title,
                    direction=item["direction"],
                    category=item["category"],
                    subdirection=item["subdirection"],
                )
            )

    if missing_titles:
        print(
            "Warning: LLM response omitted "
            f"{len(missing_titles)} title(s); marked as Uncategorized.",
            file=sys.stderr,
        )
    return categories


def classify_titles(
    titles: list[str],
    model: str,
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
) -> tuple[list[PaperCategory], TokenUsage]:
    cache = load_cache(cache_path, cache_enabled)
    categories: list[PaperCategory] = []
    uncached: list[str] = []
    token_usage = TokenUsage()

    for title in titles:
        cached = cache.get(title)
        if (
            cached
            and cached.get("direction")
            and cached.get("category")
            and cached.get("subdirection")
        ):
            categories.append(
                PaperCategory(
                    title=title,
                    direction=normalize_label(cached["direction"]),
                    category=normalize_label(cached["category"]),
                    subdirection=normalize_label(cached["subdirection"]),
                )
            )
        else:
            uncached.append(title)

    total_batches = (len(uncached) + batch_size - 1) // batch_size
    for batch_index, start in enumerate(range(0, len(uncached), batch_size), start=1):
        batch = uncached[start : start + batch_size]
        print(
            f"Classifying batch {batch_index}/{total_batches} "
            f"({len(batch)} papers) with {model}..."
        )
        batch_categories, batch_usage = classify_batch(
            batch,
            model=model,
            label_language=label_language,
            api_key=api_key,
            base_url=base_url,
            wire_api=wire_api,
            reasoning_effort=reasoning_effort,
            disable_storage=disable_storage,
        )
        token_usage.add(batch_usage)
        for item in batch_categories:
            categories.append(item)
            cache[item.title] = {
                "direction": item.direction,
                "category": item.category,
                "subdirection": item.subdirection,
            }
        save_cache(cache_path, cache, cache_enabled)
        if sleep_seconds > 0 and batch_index < total_batches:
            time.sleep(sleep_seconds)

    by_title = {item.title: item for item in categories}
    return [by_title[title] for title in titles], token_usage


def make_summary_rows(categories: list[PaperCategory]) -> list[dict[str, Any]]:
    subdirection_counts: Counter[tuple[str, str, str]] = Counter(
        (item.direction, item.category, item.subdirection) for item in categories
    )
    return [
        {
            "Direction": direction,
            "Category": category,
            "Subdirection": subdirection,
            "Num of Subdirection": count,
        }
        for (direction, category, subdirection), count in sorted(
            subdirection_counts.items(),
            key=lambda item: (
                item[0][0].casefold(),
                item[0][1].casefold(),
                item[0][2].casefold(),
            ),
        )
    ]


def make_detail_rows(categories: list[PaperCategory]) -> list[dict[str, Any]]:
    sorted_categories = sorted(
        categories,
        key=lambda item: (
            item.direction.casefold(),
            item.category.casefold(),
            item.subdirection.casefold(),
            item.title.casefold(),
        ),
    )
    return [
        {
            "Direction": item.direction,
            "Category": item.category,
            "Subdirection": item.subdirection,
            "Title": item.title,
        }
        for item in sorted_categories
    ]


def autosize_worksheet_columns(writer: pd.ExcelWriter, sheet_name: str) -> None:
    worksheet = writer.sheets[sheet_name]
    for column_cells in worksheet.columns:
        max_length = 0
        column_letter = column_cells[0].column_letter
        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            max_length = max(max_length, len(value))
        worksheet.column_dimensions[column_letter].width = min(max_length + 2, 100)


def write_xlsx(categories: list[PaperCategory], output_path: Path) -> None:
    summary_df = pd.DataFrame(make_summary_rows(categories))
    detail_df = pd.DataFrame(make_detail_rows(categories))

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="summary")
        detail_df.to_excel(writer, index=False, sheet_name="papers")

        for sheet_name in ("summary", "papers"):
            autosize_worksheet_columns(writer, sheet_name)


def print_token_usage(token_usage: TokenUsage) -> None:
    print(
        "LLM token usage for this run: "
        f"requests={token_usage.requests}, "
        f"input_tokens={token_usage.input_tokens}, "
        f"output_tokens={token_usage.output_tokens}, "
        f"total_tokens={token_usage.total_tokens}"
    )


def main() -> int:
    load_dotenv(Path(".env"))
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        print("--limit must be a positive integer.", file=sys.stderr)
        return 2
    if args.batch_size <= 0:
        print("--batch-size must be a positive integer.", file=sys.stderr)
        return 2
    try:
        url = get_url_arg(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    apply_proxy_env(args.proxy)
    api_key, base_url, wire_api, reasoning_effort, disable_storage = read_llm_env()
    print(f"LLM wire API: {wire_api}; base URL: {base_url or '(provider default)'}")

    print(f"Fetching titles from {url}...")
    if args.render:
        html = fetch_rendered_html(
            url,
            timeout=args.timeout,
            proxy=args.proxy,
            wait_seconds=args.render_wait,
            selector=args.title_selector,
        )
    else:
        html = fetch_html(url, timeout=args.timeout, proxy=args.proxy)
    titles = extract_titles(html, selector=args.title_selector)

    if not titles:
        print(
            "No paper titles found. Try passing a different --title-selector.",
            file=sys.stderr,
        )
        return 1
    if args.min_titles is not None and len(titles) < args.min_titles:
        print(
            f"Warning: extracted {len(titles)} titles, fewer than --min-titles "
            f"{args.min_titles}. Try --render, increase --render-wait, or adjust "
            "--title-selector.",
            file=sys.stderr,
        )

    print(f"Found {len(titles)} unique paper titles.")
    if args.limit is not None:
        titles = titles[: args.limit]
        print(f"Testing mode: classifying first {len(titles)} paper titles.")

    categories, token_usage = classify_titles(
        titles=titles,
        model=args.model,
        batch_size=args.batch_size,
        label_language=args.label_language,
        api_key=api_key,
        base_url=base_url,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_storage=disable_storage,
        cache_path=Path(args.cache),
        cache_enabled=not args.no_cache,
        sleep_seconds=args.sleep,
    )

    output_path = Path(args.output)
    write_xlsx(categories, output_path)
    print_token_usage(token_usage)
    print(f"Done. Wrote {len(categories)} classified papers to {output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
