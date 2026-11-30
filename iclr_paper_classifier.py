#!/usr/bin/env python3
"""Classify ICLR paper subdirections and methods from a crawler output file."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from llm_analyze import (
    TokenUsage,
    analyze_papers,
    load_dotenv,
    load_paper_records,
    print_token_usage,
    read_llm_env,
)


def parse_args() -> argparse.Namespace:
    default_model = os.getenv("LITELLM_MODEL", "").strip()
    parser = argparse.ArgumentParser(
        description=(
            "Analyze ICLR paper records produced by iclr_paper_abstract.py. "
            "The input category is treated as the fixed parent direction."
        )
    )
    parser.add_argument("--input", type=Path, default=Path("iclr_papers.json"))
    parser.add_argument("-o", "--output", type=Path, default=Path("iclr_paper_analysis.xlsx"))
    parser.add_argument(
        "--model",
        default=default_model or None,
        required=not default_model,
        help="LiteLLM model name; defaults to LITELLM_MODEL in .env.",
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--label-language", default="English")
    parser.add_argument("--cache", default=".iclr_paper_analysis_cache.json")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0)
    return parser.parse_args()


def build_iclr_prompt(
    papers: list[dict[str, Any]], label_language: str
) -> list[dict[str, str]]:
    paper_text = "\n\n".join(
        "Paper {id}\nParent category: {category}\nTitle: {title}\nAbstract: {abstract}".format(
            id=paper["id"],
            category=paper.get("category", ""),
            title=paper.get("title", ""),
            abstract=paper.get("abstract", "").strip() or "(abstract unavailable)",
        )
        for paper in papers
    )
    return [
        {
            "role": "system",
            "content": (
                "You are an experienced machine learning researcher. Analyze ICLR "
                "papers using both their titles and abstracts."
            ),
        },
        {
            "role": "user",
            "content": (
                "For each paper, the supplied parent category is fixed and must not "
                "be reclassified. Return exactly two labels:\n"
                "1. subdirection: a reusable research subarea within the supplied "
                "parent category.\n"
                "2. method: the concrete model, algorithm, or technical approach "
                "used by the paper.\n"
                f"Use {label_language} labels. Use the abstract to distinguish the "
                "research subdirection from the specific method. Keep labels concise "
                "and consistent across related papers. Do not add a third label, "
                "invent papers, or omit papers. Return JSON only using this exact "
                "shape:\n"
                '{"papers":[{"id":1,"title":"...","subdirection":"...",'
                '"method":"..."}]}\n\n'
                f"Papers:\n{paper_text}"
            ),
        },
    ]


def analyze_iclr_papers(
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
) -> tuple[list[dict[str, Any]], TokenUsage]:
    missing_category = sum(not str(paper.get("category", "")).strip() for paper in papers)
    if missing_category:
        raise ValueError(
            f"{missing_category} input paper(s) have no category. "
            "The ICLR parent category is required."
        )
    missing_abstract = sum(not str(paper.get("abstract", "")).strip() for paper in papers)
    if missing_abstract:
        raise ValueError(
            f"{missing_abstract} input paper(s) have no abstract. "
            "The ICLR analyzer requires title and abstract for every paper."
        )
    return analyze_papers(
        papers,
        model=model,
        prompt_builder=build_iclr_prompt,
        result_fields=("subdirection", "method"),
        profile="iclr",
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


def make_summary_rows(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str, str]] = Counter(
        (
            str(paper.get("category", "")),
            str(paper.get("subdirection", "")),
            str(paper.get("method", "")),
        )
        for paper in papers
    )
    return [
        {
            "Category": category,
            "Subdirection": subdirection,
            "Method": method,
            "Num of Papers": count,
        }
        for (category, subdirection, method), count in sorted(
            counts.items(), key=lambda row: tuple(value.casefold() for value in row[0])
        )
    ]


def make_detail_rows(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sorted_papers = sorted(
        papers,
        key=lambda paper: (
            str(paper.get("category", "")).casefold(),
            str(paper.get("subdirection", "")).casefold(),
            str(paper.get("method", "")).casefold(),
            str(paper.get("title", "")).casefold(),
        ),
    )
    return [
        {
            "Category": paper.get("category", ""),
            "Subdirection": paper.get("subdirection", ""),
            "Method": paper.get("method", ""),
            "Average Score": paper.get("average_score", ""),
            "Title": paper.get("title", ""),
            "Abstract": paper.get("abstract", ""),
            "URL": paper.get("url", ""),
        }
        for paper in sorted_papers
    ]


def autosize_worksheet_columns(writer: pd.ExcelWriter, sheet_name: str) -> None:
    worksheet = writer.sheets[sheet_name]
    for column_cells in worksheet.columns:
        max_length = max(
            (len(str(cell.value)) for cell in column_cells if cell.value is not None),
            default=0,
        )
        worksheet.column_dimensions[column_cells[0].column_letter].width = min(
            max_length + 2, 120
        )


def write_xlsx(papers: list[dict[str, Any]], output_path: Path) -> None:
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(make_summary_rows(papers)).to_excel(
            writer, index=False, sheet_name="summary"
        )
        pd.DataFrame(make_detail_rows(papers)).to_excel(
            writer, index=False, sheet_name="papers"
        )
        autosize_worksheet_columns(writer, "summary")
        autosize_worksheet_columns(writer, "papers")


def main() -> int:
    load_dotenv(Path(".env"))
    args = parse_args()
    if args.batch_size <= 0:
        print("--batch-size must be a positive integer.", file=sys.stderr)
        return 2
    if args.sleep < 0:
        print("--sleep must be zero or a positive number.", file=sys.stderr)
        return 2
    try:
        papers = load_paper_records(args.input)
        api_key, base_url, wire_api, reasoning_effort, disable_storage = read_llm_env()
        print(f"LLM wire API: {wire_api}; base URL: {base_url or '(provider default)'}")
        analyzed, token_usage = analyze_iclr_papers(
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
        write_xlsx(analyzed, args.output)
    except Exception as exc:
        print(f"ICLR analysis failed: {exc}", file=sys.stderr)
        return 1
    print_token_usage(token_usage)
    print(f"Done. Wrote {len(analyzed)} analyzed papers to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
