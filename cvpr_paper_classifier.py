#!/usr/bin/env python3
"""Fetch CVPR title/abstract records and classify them with an LLM."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cvpr_paper_abstract import (
    DEFAULT_ABSTRACT_SELECTOR,
    crawl_papers_from_url,
)
from llm_analyze import (
    TokenUsage,
    analyze_papers,
    load_dotenv,
    load_paper_records,
    print_token_usage,
    read_llm_env,
)

DEFAULT_CVPR_TITLE_SELECTOR = "main table tbody tr td:nth-child(1)"


@dataclass(frozen=True)
class PaperCategory:
    title: str
    direction: str
    category: str
    subcategory: str
    abstract: str = ""
    url: str = ""

    @property
    def subdirection(self) -> str:
        """Compatibility alias for the previous output field name."""
        return self.subcategory


def parse_args() -> argparse.Namespace:
    default_model = os.getenv("LITELLM_MODEL", "").strip()
    parser = argparse.ArgumentParser(
        description=(
            "Fetch CVPR papers with abstracts or read an existing paper dataset, "
            "classify each paper, and export an XLSX workbook."
        )
    )
    parser.add_argument("url", nargs="?", help="CVPR/OpenAccess paper list URL.")
    parser.add_argument(
        "-url",
        "--url",
        dest="url_option",
        help="Paper list URL. Equivalent to the positional URL.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Existing JSON/XLSX file containing Title and Abstract columns.",
    )
    parser.add_argument(
        "-o", "--output", default="cvpr_paper_topics.xlsx", help="Output XLSX path."
    )
    parser.add_argument(
        "--model",
        default=default_model or None,
        required=not default_model,
        help="LiteLLM model name; defaults to LITELLM_MODEL in .env.",
    )
    parser.add_argument(
        "--title-selector",
        default=DEFAULT_CVPR_TITLE_SELECTOR,
        help=(
            "CSS selector for paper title links or rows. "
            f"Default: {DEFAULT_CVPR_TITLE_SELECTOR!r}"
        ),
    )
    parser.add_argument(
        "--abstract-selector",
        default=DEFAULT_ABSTRACT_SELECTOR,
        help=f"CSS selector for abstracts on detail pages. Default: {DEFAULT_ABSTRACT_SELECTOR!r}",
    )
    parser.add_argument("-n", "--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--label-language", default="English")
    parser.add_argument("--cache", default=".cvpr_paper_analysis_cache.json")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-wait", type=float, default=3.0)
    parser.add_argument("--min-titles", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    return parser.parse_args()


def build_cvpr_prompt(
    papers: list[dict[str, Any]], label_language: str
) -> list[dict[str, str]]:
    paper_text = "\n\n".join(
        "Paper {id}\nTitle: {title}\nAbstract: {abstract}".format(
            id=paper["id"],
            title=paper.get("title", ""),
            abstract=paper.get("abstract", "").strip() or "(abstract unavailable)",
        )
        for paper in papers
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a senior computer vision researcher. Classify CVPR papers "
                "using both their titles and abstracts."
            ),
        },
        {
            "role": "user",
            "content": (
                "For every paper, infer three hierarchical labels:\n"
                "1. direction: broad computer vision research area.\n"
                "2. category: a reusable task or technique family within that area.\n"
                "3. subcategory: a concrete research topic or method within that category.\n"
                f"Use {label_language} labels. Keep labels concise, consistent, and reusable. "
                "Base the labels on the abstract as well as the title. Do not invent or "
                "omit papers. Return JSON only using this exact shape:\n"
                '{"papers":[{"id":1,"title":"...","direction":"...",'
                '"category":"...","subcategory":"..."}]}\n\n'
                f"Papers:\n{paper_text}"
            ),
        },
    ]


def classify_papers(
    papers: list[dict[str, Any]],
    *,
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
    analyzed, usage = analyze_papers(
        papers,
        model=model,
        prompt_builder=build_cvpr_prompt,
        result_fields=("direction", "category", "subcategory"),
        profile="cvpr",
        batch_size=batch_size,
        label_language=label_language,
        api_key=api_key,
        base_url=base_url,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_storage=disable_storage,
        cache_path=cache_path,
        cache_enabled=cache_enabled,
        sleep_seconds=sleep_seconds,
    )
    return [
        PaperCategory(
            title=str(item.get("title", "")),
            abstract=str(item.get("abstract", "")),
            url=str(item.get("url", "")),
            direction=str(item["direction"]),
            category=str(item["category"]),
            subcategory=str(item["subcategory"]),
        )
        for item in analyzed
    ], usage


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
    """Keep the old title-only Python interface for existing callers."""
    return classify_papers(
        [{"title": title, "abstract": ""} for title in titles],
        model=model,
        batch_size=batch_size,
        label_language=label_language,
        api_key=api_key,
        base_url=base_url,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_storage=disable_storage,
        cache_path=cache_path,
        cache_enabled=cache_enabled,
        sleep_seconds=sleep_seconds,
    )


def make_summary_rows(categories: list[PaperCategory]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str, str]] = Counter(
        (item.direction, item.category, item.subcategory) for item in categories
    )
    return [
        {
            "Direction": direction,
            "Category": category,
            "Subcategory": subcategory,
            "Num of Papers": count,
        }
        for (direction, category, subcategory), count in sorted(
            counts.items(), key=lambda row: tuple(value.casefold() for value in row[0])
        )
    ]


def make_detail_rows(categories: list[PaperCategory]) -> list[dict[str, Any]]:
    sorted_categories = sorted(
        categories,
        key=lambda item: (
            item.direction.casefold(),
            item.category.casefold(),
            item.subcategory.casefold(),
            item.title.casefold(),
        ),
    )
    return [
        {
            "Direction": item.direction,
            "Category": item.category,
            "Subcategory": item.subcategory,
            "Title": item.title,
            "Abstract": item.abstract,
            "URL": item.url,
        }
        for item in sorted_categories
    ]


def autosize_worksheet_columns(writer: pd.ExcelWriter, sheet_name: str) -> None:
    worksheet = writer.sheets[sheet_name]
    for column_cells in worksheet.columns:
        max_length = max(
            (len(str(cell.value)) for cell in column_cells if cell.value is not None),
            default=0,
        )
        worksheet.column_dimensions[column_cells[0].column_letter].width = min(
            max_length + 2, 100
        )


def write_xlsx(categories: list[PaperCategory], output_path: Path) -> None:
    summary_df = pd.DataFrame(make_summary_rows(categories))
    detail_df = pd.DataFrame(make_detail_rows(categories))
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="summary")
        detail_df.to_excel(writer, index=False, sheet_name="papers")
        autosize_worksheet_columns(writer, "summary")
        autosize_worksheet_columns(writer, "papers")


def get_url_arg(args: argparse.Namespace) -> str | None:
    return args.url_option or args.url


def main() -> int:
    load_dotenv(Path(".env"))
    args = parse_args()
    url = get_url_arg(args)
    if bool(args.input) == bool(url):
        print("Pass exactly one of a paper list URL or --input.", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit <= 0:
        print("--limit must be a positive integer.", file=sys.stderr)
        return 2
    if args.batch_size <= 0:
        print("--batch-size must be a positive integer.", file=sys.stderr)
        return 2
    if args.sleep < 0:
        print("--sleep must be zero or a positive number.", file=sys.stderr)
        return 2

    if args.input:
        papers = load_paper_records(args.input)
    else:
        papers = [
            {
                "title": paper.title,
                "abstract": paper.abstract,
                "url": paper.url,
            }
            for paper in crawl_papers_from_url(
                url,
                title_selector=args.title_selector,
                abstract_selector=args.abstract_selector,
                timeout=args.timeout,
                proxy=args.proxy,
                render=args.render,
                render_wait=args.render_wait,
                sleep_seconds=args.sleep,
                limit=args.limit,
                cache_path=Path(".cvpr_paper_abstract_cache.json"),
                cache_enabled=not args.no_cache,
                strict=True,
            )
        ]

    if args.limit is not None and args.input:
        papers = papers[: args.limit]
    if args.min_titles is not None and len(papers) < args.min_titles:
        print(
            f"Warning: loaded {len(papers)} papers, fewer than --min-titles "
            f"{args.min_titles}.",
            file=sys.stderr,
        )
    missing_abstracts = sum(not str(paper.get("abstract", "")).strip() for paper in papers)
    if missing_abstracts:
        print(
            f"Input contains {missing_abstracts} paper(s) without abstracts. "
            "The CVPR analyzer requires title and abstract for every paper.",
            file=sys.stderr,
        )
        return 1

    api_key, base_url, wire_api, reasoning_effort, disable_storage = read_llm_env()
    print(f"LLM wire API: {wire_api}; base URL: {base_url or '(provider default)'}")
    categories, token_usage = classify_papers(
        papers,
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
