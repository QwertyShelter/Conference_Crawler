#!/usr/bin/env python3
"""Filter high-scoring ICLR papers for method- and principle-oriented work."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment
from tqdm.auto import tqdm

from llm_analyze import (
    TokenUsage,
    analyze_papers,
    load_dotenv,
    load_paper_records,
    print_token_usage,
    read_llm_env,
)


KEEP_CATEGORIES = {"方法型", "原理性"}
APPLICATION_CATEGORY = "应用型"


def parse_args() -> argparse.Namespace:
    default_model = os.getenv("LITELLM_MODEL", "").strip()
    parser = argparse.ArgumentParser(
        description=(
            "Keep ICLR papers scoring at least the threshold, classify their main "
            "contribution, and export method- or principle-oriented papers."
        )
    )
    parser.add_argument("--input", type=Path, default=Path("iclr_papers.xlsx"))
    parser.add_argument("-o", "--output", type=Path, default=Path("iclr_paper_filter.xlsx"))
    parser.add_argument("--min-score", type=float, default=3.5)
    parser.add_argument(
        "--model",
        default=default_model or None,
        required=not default_model,
        help="LiteLLM model name; defaults to LITELLM_MODEL in .env.",
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--cache", default=".iclr_paper_filter_cache.json")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0)
    return parser.parse_args()


def build_filter_prompt(
    papers: list[dict[str, Any]], label_language: str
) -> list[dict[str, str]]:
    paper_text = "\n\n".join(
        "Paper {id}\nTitle: {title}\nAbstract: {abstract}".format(
            id=paper["id"],
            title=paper.get("title", ""),
            abstract=paper.get("abstract", "").strip(),
        )
        for paper in papers
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a careful machine learning research analyst. Judge papers "
                "by their core contribution, using both title and abstract."
            ),
        },
        {
            "role": "user",
            "content": (
                "For each paper, choose exactly one category:\n"
                "- 原理性: the main contribution establishes, explains, or analyzes a "
                "general principle, mechanism, theory, or foundation.\n"
                "- 方法型: the main contribution is a reusable algorithm, model, "
                "architecture, optimization method, or training/inference technique.\n"
                "- 应用型: the work mainly applies established methods to a particular "
                "domain or task, with no substantial new general method or principle.\n\n"
                "Prefer 原理性 or 方法型 when the paper makes that contribution, even "
                "if it is evaluated on an application. Classify a paper as 应用型 when "
                "its main contribution is the application itself. The final report will "
                "exclude 应用型 papers.\n"
                f"Write Detail in {label_language}: one concise sentence explaining "
                "the paper's contribution based only on its title and abstract. Do not "
                "invent details. Return JSON only in this exact shape:\n"
                '{"papers":[{"id":1,"title":"...","category":"方法型",'
                '"detail":"..."}]}\n\n'
                f"Papers:\n{paper_text}"
            ),
        },
    ]


def analyze_filter_papers(
    papers: list[dict[str, Any]],
    *,
    model: str,
    batch_size: int,
    api_key: str | None,
    base_url: str | None,
    wire_api: str,
    reasoning_effort: str | None,
    disable_storage: bool,
    cache_path: Path,
    cache_enabled: bool,
    sleep_seconds: float,
) -> tuple[list[dict[str, Any]], TokenUsage]:
    return analyze_papers(
        papers,
        model=model,
        prompt_builder=build_filter_prompt,
        result_fields=("category", "detail"),
        profile="iclr_filter",
        batch_size=batch_size,
        label_language="Chinese",
        api_key=api_key,
        base_url=base_url,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_storage=disable_storage,
        cache_path=cache_path,
        cache_enabled=cache_enabled,
        sleep_seconds=sleep_seconds,
    )


def parse_score(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        score = float(value)
        return score if math.isfinite(score) else None
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)(?!\d)", str(value))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def filter_by_score(
    papers: list[dict[str, Any]], min_score: float
) -> list[dict[str, Any]]:
    selected = []
    for paper in tqdm(papers, desc="Score filter", unit="paper", dynamic_ncols=True):
        raw_score = paper.get("average_score")
        if raw_score is None or not str(raw_score).strip():
            raw_score = paper.get("score")
        score = parse_score(raw_score)
        if score is None:
            tqdm.write(
                f"Warning: could not read score for {paper.get('title', '')!r}; skipped.",
                file=sys.stderr,
            )
            continue
        if score >= min_score:
            selected.append({**paper, "average_score": score})
    return selected


def normalize_category(value: str) -> str | None:
    label = re.sub(r"\s+", "", value)
    if "原理" in label:
        return "原理性"
    if "方法" in label:
        return "方法型"
    if "应用" in label or "應用" in label:
        return APPLICATION_CATEGORY
    return None


def make_output_rows(papers: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for paper in papers:
        category = normalize_category(str(paper.get("category", "")))
        if category not in KEEP_CATEGORIES:
            continue
        rows.append(
            {
                "Title": str(paper.get("title", "")),
                "Category": category,
                "Detail": str(paper.get("detail", "")),
            }
        )
    return rows


def write_xlsx(rows: list[dict[str, str]], output_path: Path) -> None:
    frame = pd.DataFrame(rows, columns=["Title", "Category", "Detail"])
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="papers")
        worksheet = writer.sheets["papers"]
        for column_cells in worksheet.columns:
            max_length = max(
                (len(str(cell.value)) for cell in column_cells if cell.value is not None),
                default=0,
            )
            for cell in column_cells:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                max_length + 2, 100
            )


def main() -> int:
    load_dotenv(Path(".env"))
    args = parse_args()
    if args.min_score < 0:
        print("--min-score must be zero or a positive number.", file=sys.stderr)
        return 2
    if args.batch_size <= 0:
        print("--batch-size must be a positive integer.", file=sys.stderr)
        return 2
    if args.sleep < 0:
        print("--sleep must be zero or a positive number.", file=sys.stderr)
        return 2

    try:
        papers = load_paper_records(args.input)
        if not any("average_score" in paper or "score" in paper for paper in papers):
            raise ValueError(
                "Input workbook needs an Average Score or Score column."
            )
        selected = filter_by_score(papers, args.min_score)
        print(f"Kept {len(selected)}/{len(papers)} papers with score >= {args.min_score}.")
        missing_abstract = sum(not str(paper.get("abstract", "")).strip() for paper in selected)
        if missing_abstract:
            raise ValueError(
                f"{missing_abstract} high-scoring paper(s) have no abstract; "
                "the filter requires title and abstract."
            )

        if not selected:
            write_xlsx([], args.output)
            print(f"No papers met the score threshold. Wrote an empty workbook to {args.output}.")
            return 0

        api_key, base_url, wire_api, reasoning_effort, disable_storage = read_llm_env()
        print(f"LLM wire API: {wire_api}; base URL: {base_url or '(provider default)'}")
        analyzed, token_usage = analyze_filter_papers(
            selected,
            model=args.model,
            batch_size=args.batch_size,
            api_key=api_key,
            base_url=base_url,
            wire_api=wire_api,
            reasoning_effort=reasoning_effort,
            disable_storage=disable_storage,
            cache_path=Path(args.cache),
            cache_enabled=not args.no_cache,
            sleep_seconds=args.sleep,
        )
        rows = make_output_rows(analyzed)
        write_xlsx(rows, args.output)
    except Exception as exc:
        print(f"ICLR filter failed: {exc}", file=sys.stderr)
        return 1

    excluded = len(analyzed) - len(rows)
    print_token_usage(token_usage)
    print(
        f"Done. Kept {len(rows)} method/principle papers and excluded "
        f"{excluded} application/uncategorized papers. Wrote {args.output}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
