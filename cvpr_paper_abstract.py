#!/usr/bin/env python3
"""Crawl CVPR paper titles and abstracts, then export them to XLSX."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
import pandas as pd
from openpyxl.styles import Alignment
from selectolax.parser import HTMLParser


DEFAULT_TITLE_SELECTOR = "body > div:nth-of-type(3) dl dt a"
DEFAULT_ABSTRACT_SELECTOR = "body > div:nth-of-type(3) dl div:nth-of-type(3)"
DEFAULT_OUTPUT = "cvpr_paper_abstracts.xlsx"
DEFAULT_CACHE = ".cvpr_paper_abstract_cache.json"
DEFAULT_FILTER_XLSX = "result.xlsx"
DEFAULT_FILTER_RANGE = "B:B"


@dataclass(frozen=True)
class PaperLink:
    title: str
    url: str


@dataclass(frozen=True)
class PaperAbstract:
    title: str
    abstract: str
    url: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Crawl paper links from a CVPR/OpenAccess page, open each paper page, "
            "extract the abstract, and write title/abstract rows to an XLSX file."
        )
    )
    parser.add_argument("url", nargs="?", help="CVPR/OpenAccess paper list page URL.")
    parser.add_argument(
        "-url",
        "--url",
        dest="url_option",
        help="CVPR/OpenAccess paper list page URL. Equivalent to positional url.",
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help="Only crawl the first N papers. Useful for quick tests.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output XLSX path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--title-selector",
        default=DEFAULT_TITLE_SELECTOR,
        help=(
            "CSS selector for paper title links on the list page. "
            "The default matches /html/body/div[3]/dl/dt/a. "
            f"Default: {DEFAULT_TITLE_SELECTOR!r}"
        ),
    )
    parser.add_argument(
        "--abstract-selector",
        default=DEFAULT_ABSTRACT_SELECTOR,
        help=(
            "CSS selector for the abstract text on each paper page. "
            "The default matches /html/body/div[3]/dl/div[3]. "
            f"Default: {DEFAULT_ABSTRACT_SELECTOR!r}"
        ),
    )
    parser.add_argument(
        "--filter-xlsx",
        default=DEFAULT_FILTER_XLSX,
        help=(
            "Input XLSX containing titles to keep before crawling abstracts. "
            f"Default: {DEFAULT_FILTER_XLSX}"
        ),
    )
    parser.add_argument(
        "--filter-sheet",
        default="0",
        help=(
            "Sheet name or zero-based sheet index in --filter-xlsx. "
            "Default: 0"
        ),
    )
    parser.add_argument(
        "--filter-range",
        default=DEFAULT_FILTER_RANGE,
        help=(
            "Excel range to read titles from, for example B1:B123 or B:B. "
            f"Default: {DEFAULT_FILTER_RANGE}"
        ),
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
        help="Optional proxy URL, for example http://127.0.0.1:7890.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Use Playwright to render pages before extracting content.",
    )
    parser.add_argument(
        "--render-wait",
        type=float,
        default=3.0,
        help="Extra seconds to wait after page load when --render is used. Default: 3",
    )
    parser.add_argument(
        "--min-papers",
        type=int,
        default=None,
        help="Warn if fewer than this many paper links are extracted.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between detail-page requests. Default: 0",
    )
    parser.add_argument(
        "--cache",
        default=DEFAULT_CACHE,
        help=f"JSON cache path for fetched abstracts. Default: {DEFAULT_CACHE}",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore and do not update the local abstract cache.",
    )
    parser.add_argument(
        "--no-title-filter",
        action="store_true",
        help="Do not filter crawled paper links by titles from --filter-xlsx.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail the run if a detail page cannot be fetched or has no abstract.",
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


def make_http_client(timeout: float, proxy: str | None) -> httpx.Client:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        )
    }
    return httpx.Client(
        headers=headers,
        follow_redirects=True,
        timeout=timeout,
        proxy=proxy,
        trust_env=proxy is not None,
    )


def fetch_html(client: httpx.Client, url: str) -> str:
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


def fetch_page(
    client: httpx.Client,
    url: str,
    args: argparse.Namespace,
    wait_selector: str,
) -> str:
    if args.render:
        return fetch_rendered_html(
            url,
            timeout=args.timeout,
            proxy=args.proxy,
            wait_seconds=args.render_wait,
            selector=wait_selector,
        )
    return fetch_html(client, url)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_title_key(title: str) -> str:
    return normalize_text(title).casefold()


def parse_sheet_name(value: str) -> int | str:
    value = value.strip()
    if value.isdecimal():
        return int(value)
    return value


def parse_excel_range(cell_range: str) -> tuple[str, int | None, int | None]:
    match = re.fullmatch(
        r"\s*([A-Za-z]+)(\d*)\s*(?::\s*([A-Za-z]+)?(\d*)\s*)?",
        cell_range,
    )
    if not match:
        raise ValueError(
            "Unsupported --filter-range. Use forms like B1:B123, B:B, or B."
        )

    start_col, raw_start_row, end_col, raw_end_row = match.groups()
    column = start_col.upper()
    end_column = (end_col or start_col).upper()
    if end_column != column:
        raise ValueError("--filter-range must refer to a single Excel column.")

    start_row = int(raw_start_row) if raw_start_row else None
    end_row = int(raw_end_row) if raw_end_row else None
    if start_row is not None and start_row <= 0:
        raise ValueError("--filter-range start row must be positive.")
    if end_row is not None and end_row <= 0:
        raise ValueError("--filter-range end row must be positive.")
    if start_row is not None and end_row is not None and start_row > end_row:
        raise ValueError("--filter-range start row cannot be greater than end row.")

    return column, start_row, end_row


def load_title_filter(
    xlsx_path: Path,
    sheet_name: int | str,
    cell_range: str,
) -> set[str]:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Title filter XLSX not found: {xlsx_path}")

    column, start_row, end_row = parse_excel_range(cell_range)
    read_kwargs: dict[str, Any] = {
        "sheet_name": sheet_name,
        "header": None,
        "usecols": column,
    }
    if start_row is not None:
        read_kwargs["skiprows"] = start_row - 1
    if start_row is not None and end_row is not None:
        read_kwargs["nrows"] = end_row - start_row + 1

    df = pd.read_excel(xlsx_path, **read_kwargs)
    titles: set[str] = set()
    for value in df.iloc[:, 0].dropna():
        title = normalize_text(str(value))
        if title:
            titles.add(normalize_title_key(title))
    return titles


def extract_paper_links(html: str, base_url: str, selector: str) -> list[PaperLink]:
    tree = HTMLParser(html)
    links: list[PaperLink] = []
    seen_urls: set[str] = set()

    for node in tree.css(selector):
        href = node.attributes.get("href", "").strip()
        title_node = node
        if not href:
            link = node.css_first("a")
            if link is not None:
                href = link.attributes.get("href", "").strip()
                title_node = link
        title = normalize_text(title_node.text())
        if not title or not href:
            continue

        absolute_url = urljoin(base_url, href)
        if absolute_url in seen_urls:
            continue

        seen_urls.add(absolute_url)
        links.append(PaperLink(title=title, url=absolute_url))

    return links


def extract_abstract(html: str, selector: str) -> str:
    tree = HTMLParser(html)
    node = tree.css_first(selector)
    if node is None:
        return ""
    return normalize_text(node.text())


def filter_links_by_titles(
    links: list[PaperLink],
    title_filter: set[str],
) -> list[PaperLink]:
    if not title_filter:
        return []
    return [
        link
        for link in links
        if normalize_title_key(link.title) in title_filter
    ]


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
        str(url): {
            "title": str(value.get("title", "")).strip(),
            "abstract": str(value.get("abstract", "")).strip(),
        }
        for url, value in data.items()
        if isinstance(value, dict)
    }


def save_cache(path: Path, cache: dict[str, dict[str, str]], enabled: bool) -> None:
    if not enabled:
        return
    path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def crawl_abstracts(
    links: list[PaperLink],
    client: httpx.Client,
    args: argparse.Namespace,
) -> list[PaperAbstract]:
    cache_enabled = not args.no_cache
    cache_path = Path(args.cache)
    cache = load_cache(cache_path, cache_enabled)
    papers: list[PaperAbstract] = []
    total = len(links)

    for index, link in enumerate(links, start=1):
        cached = cache.get(link.url)
        if cached and cached.get("abstract"):
            print(f"[{index}/{total}] cached: {link.title}")
            papers.append(
                PaperAbstract(
                    title=cached.get("title") or link.title,
                    abstract=cached["abstract"],
                    url=link.url,
                )
            )
            continue

        print(f"[{index}/{total}] fetching: {link.title}")
        try:
            detail_html = fetch_page(
                client,
                link.url,
                args=args,
                wait_selector=args.abstract_selector,
            )
            abstract = extract_abstract(detail_html, selector=args.abstract_selector)
        except Exception as exc:
            if args.strict:
                raise RuntimeError(f"Failed to fetch detail page: {link.url}") from exc
            print(f"Warning: failed to fetch {link.url}: {exc}", file=sys.stderr)
            abstract = ""

        if not abstract:
            message = f"No abstract found for {link.title} ({link.url})."
            if args.strict:
                raise RuntimeError(message)
            print(f"Warning: {message}", file=sys.stderr)

        paper = PaperAbstract(title=link.title, abstract=abstract, url=link.url)
        papers.append(paper)
        cache[link.url] = {"title": paper.title, "abstract": paper.abstract}
        save_cache(cache_path, cache, cache_enabled)

        if args.sleep > 0 and index < total:
            time.sleep(args.sleep)

    return papers


def crawl_papers_from_url(
    url: str,
    *,
    title_selector: str = DEFAULT_TITLE_SELECTOR,
    abstract_selector: str = DEFAULT_ABSTRACT_SELECTOR,
    timeout: float = 30.0,
    proxy: str | None = None,
    render: bool = False,
    render_wait: float = 3.0,
    sleep_seconds: float = 0.0,
    limit: int | None = None,
    cache_path: Path = Path(DEFAULT_CACHE),
    cache_enabled: bool = True,
    strict: bool = True,
) -> list[PaperAbstract]:
    """Fetch title links and abstracts for callers that need records in memory."""
    args = argparse.Namespace(
        timeout=timeout,
        proxy=proxy,
        render=render,
        render_wait=render_wait,
        abstract_selector=abstract_selector,
        strict=strict,
        sleep=sleep_seconds,
        no_cache=not cache_enabled,
        cache=str(cache_path),
    )
    apply_proxy_env(proxy)
    with make_http_client(timeout=timeout, proxy=proxy) as client:
        list_html = fetch_page(client, url, args=args, wait_selector=title_selector)
        links = extract_paper_links(list_html, base_url=url, selector=title_selector)
        if not links:
            raise ValueError(
                "No paper links found. Check --title-selector and make sure it "
                "selects title links or rows containing title links."
            )
        if limit is not None:
            links = links[:limit]
        return crawl_abstracts(links=links, client=client, args=args)


def make_detail_rows(papers: list[PaperAbstract]) -> list[dict[str, str]]:
    return [
        {
            "Title": paper.title,
            "Abstract": paper.abstract,
            "URL": paper.url,
        }
        for paper in papers
    ]


def autosize_worksheet_columns(writer: pd.ExcelWriter, sheet_name: str) -> None:
    worksheet = writer.sheets[sheet_name]
    for column_cells in worksheet.columns:
        max_length = 0
        column_letter = column_cells[0].column_letter
        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            max_length = max(max_length, len(value))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        worksheet.column_dimensions[column_letter].width = min(max_length + 2, 120)


def write_xlsx(papers: list[PaperAbstract], output_path: Path) -> None:
    detail_df = pd.DataFrame(make_detail_rows(papers))

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        detail_df.to_excel(writer, index=False, sheet_name="papers")
        autosize_worksheet_columns(writer, "papers")


def main() -> int:
    args = parse_args()

    if args.limit is not None and args.limit <= 0:
        print("--limit must be a positive integer.", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("--timeout must be a positive number.", file=sys.stderr)
        return 2
    if args.sleep < 0:
        print("--sleep must be zero or a positive number.", file=sys.stderr)
        return 2

    try:
        url = get_url_arg(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    title_filter: set[str] | None = None
    if not args.no_title_filter:
        try:
            title_filter = load_title_filter(
                xlsx_path=Path(args.filter_xlsx),
                sheet_name=parse_sheet_name(args.filter_sheet),
                cell_range=args.filter_range,
            )
        except Exception as exc:
            print(f"Failed to load title filter: {exc}", file=sys.stderr)
            return 2
        print(
            f"Loaded {len(title_filter)} title filters from "
            f"{args.filter_xlsx} {args.filter_range}."
        )
        if not title_filter:
            print("No valid titles found in --filter-xlsx.", file=sys.stderr)
            return 1

    apply_proxy_env(args.proxy)
    with make_http_client(timeout=args.timeout, proxy=args.proxy) as client:
        print(f"Fetching paper links from {url}...")
        list_html = fetch_page(
            client,
            url,
            args=args,
            wait_selector=args.title_selector,
        )
        links = extract_paper_links(
            list_html,
            base_url=url,
            selector=args.title_selector,
        )

        if not links:
            print(
                "No paper links found. Try passing a different --title-selector.",
                file=sys.stderr,
            )
            return 1

        if args.min_papers is not None and len(links) < args.min_papers:
            print(
                f"Warning: extracted {len(links)} links, fewer than --min-papers "
                f"{args.min_papers}. Try --render, increase --render-wait, or adjust "
                "--title-selector.",
                file=sys.stderr,
            )

        print(f"Found {len(links)} unique paper links.")
        if title_filter is not None:
            original_count = len(links)
            links = filter_links_by_titles(links, title_filter)
            print(
                f"Matched {len(links)}/{original_count} paper links "
                "against the XLSX title filter."
            )
            if not links:
                print(
                    "No paper links matched titles from --filter-xlsx.",
                    file=sys.stderr,
                )
                return 1

        if args.limit is not None:
            links = links[: args.limit]
            print(f"Testing mode: crawling first {len(links)} papers.")

        papers = crawl_abstracts(links=links, client=client, args=args)

    output_path = Path(args.output)
    write_xlsx(papers, output_path)
    print(f"Done. Wrote {len(papers)} papers to {output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
