#!/usr/bin/env python3
"""Crawl ICLR paper titles, abstracts, categories, and scores from the review site."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment
from tqdm.auto import tqdm


DEFAULT_URL = "https://47.108.50.221:18443/"
DEFAULT_ROW_XPATH = "/html/body/main/section[7]/div[5]/table/tbody/tr"
DEFAULT_SCORE_XPATH = "./td[3]"
DEFAULT_PAGINATION_XPATH = "/html/body/main/section[7]/div[6]/div"
DEFAULT_CATEGORY_SELECT_XPATH = "/html/body/main/section[7]/div[2]/select[3]"
DEFAULT_DIALOG_XPATH = "/html/body/dialog[1]"
DEFAULT_TITLE_XPATH = "/html/body/dialog[1]/div/h2"
DEFAULT_ABSTRACT_XPATH = "/html/body/dialog[1]/div/p[1]"
DEFAULT_CATEGORY = "generative models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select ICLR paper categories, collect papers with average score above "
            "the threshold, and save title/abstract records."
        )
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help=(
            "Category text to match against the page's select options. Can be repeated. "
            f"Default: {DEFAULT_CATEGORY!r}. Matching ignores case."
        ),
    )
    parser.add_argument("--min-score", type=float, default=3.0)
    parser.add_argument("--output", type=Path, default=Path("iclr_papers.xlsx"))
    parser.add_argument("--json-output", type=Path, default=Path("iclr_papers.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--ignore-https-errors", action="store_true")
    parser.add_argument("--row-xpath", default=DEFAULT_ROW_XPATH)
    parser.add_argument(
        "--row-click-selector",
        default="xpath=./td[2]/div[1]/button",
        help=(
            "CSS selector or XPath relative to a row for the click target. "
            "Default: xpath=./td[2]/div[1]/button"
        ),
    )
    parser.add_argument("--score-xpath", default=DEFAULT_SCORE_XPATH)
    parser.add_argument("--pagination-xpath", default=DEFAULT_PAGINATION_XPATH)
    parser.add_argument("--category-select-xpath", default=DEFAULT_CATEGORY_SELECT_XPATH)
    parser.add_argument("--dialog-xpath", default=DEFAULT_DIALOG_XPATH)
    parser.add_argument("--title-xpath", default=DEFAULT_TITLE_XPATH)
    parser.add_argument("--abstract-xpath", default=DEFAULT_ABSTRACT_XPATH)
    parser.add_argument(
        "--dialog-close-selector",
        default=None,
        help="Optional CSS selector for the dialog close control.",
    )
    parser.add_argument(
        "--next-page-selector",
        default=None,
        help="Optional selector for the next-page control inside the pagination container.",
    )
    parser.add_argument(
        "--next-page-text",
        default="next",
        help="Text or aria-label for the next-page control. Default: next",
    )
    return parser.parse_args()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_category(value: str) -> str:
    return normalize_text(value).casefold()


def xpath_locator(page: Any, xpath: str) -> Any:
    return page.locator(f"xpath={xpath}")


def parse_average_score(value: str) -> float | None:
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)(?!\d)", normalize_text(value))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def choose_category_option(select: Any, requested: str) -> tuple[str, str]:
    options = select.locator("option")
    choices = []
    for index in range(options.count()):
        option = options.nth(index)
        label = normalize_text(option.inner_text())
        if not label:
            continue
        value = option.get_attribute("value")
        choices.append((label, value))

    needle = normalize_category(requested)
    matches = [(label, value) for label, value in choices if needle in normalize_category(label)]
    exact_matches = [(label, value) for label, value in matches if normalize_category(label) == needle]
    if exact_matches:
        matches = exact_matches
    if len(matches) == 1:
        label, value = matches[0]
        return label, value if value is not None else label
    if len(matches) > 1:
        raise ValueError(
            f"Category {requested!r} matches multiple options: "
            + ", ".join(label for label, _ in matches)
        )
    raise ValueError(
        f"No category option matches {requested!r}. Available options: "
        + ", ".join(label for label, _ in choices)
    )


def select_category(page: Any, args: argparse.Namespace, requested: str) -> str:
    select = xpath_locator(page, args.category_select_xpath)
    select.wait_for(state="visible", timeout=int(args.timeout * 1000))
    label, option_value = choose_category_option(select, requested)
    select.select_option(value=option_value)
    page.wait_for_timeout(400)
    return label


def get_page_rows(page: Any, args: argparse.Namespace) -> Any:
    return xpath_locator(page, args.row_xpath)


def page_fingerprint(page: Any, args: argparse.Namespace) -> str:
    rows = get_page_rows(page, args)
    return "\n".join(normalize_text(rows.nth(i).inner_text()) for i in range(rows.count()))


def is_disabled(locator: Any) -> bool:
    if locator.get_attribute("disabled") is not None:
        return True
    if (locator.get_attribute("aria-disabled") or "").casefold() == "true":
        return True
    classes = (locator.get_attribute("class") or "").casefold().split()
    return "disabled" in classes


def get_next_page_control(page: Any, args: argparse.Namespace) -> Any | None:
    pagination = xpath_locator(page, args.pagination_xpath)
    if args.next_page_selector:
        selector = args.next_page_selector
        control = pagination.locator(f"xpath={selector}" if selector.startswith("/") else selector)
        return control.first if control.count() else None

    controls = pagination.locator("button, a, [role='button']")
    wanted = args.next_page_text.casefold().strip()
    known_next_labels = {
        wanted,
        "next",
        "next page",
        "下一页",
        ">",
        "›",
        "»",
        "arrow_forward",
    }
    for index in range(controls.count()):
        control = controls.nth(index)
        label = normalize_text(
            " ".join(
                part or ""
                for part in (
                    control.inner_text(),
                    control.get_attribute("aria-label"),
                    control.get_attribute("title"),
                )
            )
        ).casefold()
        if label in known_next_labels or any(
            label.endswith(" " + next_label) for next_label in known_next_labels if next_label
        ):
            return control

    # Some paginators expose numbered controls without a next label. Advance
    # from the currently active page number when its following sibling exists.
    current_index = None
    for index in range(controls.count()):
        control = controls.nth(index)
        current = (control.get_attribute("aria-current") or "").casefold() == "page"
        classes = (control.get_attribute("class") or "").casefold().split()
        current = current or bool({"active", "current", "selected"} & set(classes))
        if current:
            current_index = index
            break
    if current_index is not None and current_index + 1 < controls.count():
        candidate = controls.nth(current_index + 1)
        if not is_disabled(candidate):
            return candidate
    return None


def close_dialog(
    page: Any,
    dialog: Any,
    timeout_ms: int,
    close_selector: str | None = None,
) -> None:
    if close_selector:
        close_button = dialog.locator(close_selector)
        if close_button.count():
            close_button.first.click()
            dialog.wait_for(state="hidden", timeout=timeout_ms)
            return

    page.keyboard.press("Escape")
    try:
        dialog.wait_for(state="hidden", timeout=min(timeout_ms, 1200))
        return
    except Exception:
        pass

    buttons = dialog.locator("button, [role='button'], [aria-label]")
    for index in range(buttons.count()):
        button = buttons.nth(index)
        label = normalize_text(
            " ".join(
                part or ""
                for part in (
                    button.inner_text(),
                    button.get_attribute("aria-label"),
                    button.get_attribute("title"),
                )
            )
        ).casefold()
        if any(token in label for token in ("close", "dismiss", "×", "✕", "关闭")):
            button.click()
            dialog.wait_for(state="hidden", timeout=timeout_ms)
            return
    raise RuntimeError("The paper dialog did not close with Escape; add a close button selector.")


def collect_row_paper(
    page: Any,
    row: Any,
    args: argparse.Namespace,
    category: str,
    score: float,
) -> dict[str, Any]:
    dialog = xpath_locator(page, args.dialog_xpath)
    if not dialog.is_visible():
        targets = []
        if args.row_click_selector:
            selected_target = row.locator(args.row_click_selector)
            if selected_target.count():
                targets.append(selected_target.first)
        buttons = row.locator("button, [role='button']")
        if buttons.count():
            targets.append(buttons.first)
        targets.append(row)

        opened = False
        errors = []
        for target in targets:
            try:
                target.click(timeout=min(int(args.timeout * 1000), 5000))
                dialog.wait_for(
                    state="visible", timeout=min(int(args.timeout * 1000), 2500)
                )
                opened = True
                break
            except Exception as exc:
                errors.append(str(exc).splitlines()[0])
        if not opened:
            raise RuntimeError(
                "Clicking the configured row target, row buttons, and the row itself "
                "did not open the paper dialog. Check --row-click-selector. "
                f"Attempts: {'; '.join(errors)}"
            )

    title_node = xpath_locator(page, args.title_xpath)
    abstract_node = xpath_locator(page, args.abstract_xpath)
    title_node.wait_for(state="visible", timeout=int(args.timeout * 1000))
    title = normalize_text(title_node.inner_text())
    abstract = normalize_text(abstract_node.inner_text()) if abstract_node.count() else ""
    close_dialog(
        page,
        dialog,
        int(args.timeout * 1000),
        close_selector=args.dialog_close_selector,
    )
    if not title:
        raise RuntimeError("The open paper dialog has no title at the configured XPath.")
    if not abstract:
        tqdm.write(f"Warning: no abstract found for {title!r}.", file=sys.stderr)
    return {
        "category": category,
        "average_score": score,
        "title": title,
        "abstract": abstract,
        "url": page.url,
    }


def crawl_category(page: Any, args: argparse.Namespace, requested_category: str) -> list[dict[str, Any]]:
    category = select_category(page, args, requested_category)
    print(f"Selected category: {category}")
    records: list[dict[str, Any]] = []
    seen_page_signatures: set[str] = set()
    page_number = 1

    while True:
        rows = get_page_rows(page, args)
        if rows.count() == 0:
            try:
                rows.first.wait_for(state="visible", timeout=int(args.timeout * 1000))
            except Exception:
                print(f"No paper rows found for category {category!r}.")
                return records
        rows.first.wait_for(state="visible", timeout=int(args.timeout * 1000))
        signature = page_fingerprint(page, args)
        if signature in seen_page_signatures:
            raise RuntimeError("Pagination returned to a page that was already crawled.")
        seen_page_signatures.add(signature)

        row_count = rows.count()
        for index in tqdm(
            range(row_count),
            desc=f"{category} page {page_number}",
            unit="paper",
            dynamic_ncols=True,
            leave=False,
        ):
            row = get_page_rows(page, args).nth(index)
            score_node = row.locator(f"xpath={args.score_xpath}")
            score_text = score_node.inner_text()
            score = parse_average_score(score_text)
            if score is None:
                tqdm.write(
                    f"Warning: could not parse average score {score_text!r}.",
                    file=sys.stderr,
                )
                continue
            if score < args.min_score:
                continue
            records.append(collect_row_paper(page, row, args, category, score))
            if args.limit is not None and len(records) >= args.limit:
                return records
            if args.sleep > 0:
                time.sleep(args.sleep)

        next_control = get_next_page_control(page, args)
        if next_control is None:
            pagination = xpath_locator(page, args.pagination_xpath)
            if pagination.count() and pagination.locator("button, a, [role='button']").count():
                print(
                    "Warning: could not identify the next-page control; stopping after "
                    "the current page. Set --next-page-selector or --next-page-text.",
                    file=sys.stderr,
                )
            break
        if is_disabled(next_control):
            break
        old_fingerprint = page_fingerprint(page, args)
        next_control.click()
        page.wait_for_function(
            """({xpath, oldText}) => {
                const result = document.evaluate(
                    xpath, document, null, XPathResult.ORDERED_NODE_SNAPSHOT_TYPE, null
                );
                const current = Array.from(
                    {length: result.snapshotLength}, (_, index) =>
                        result.snapshotItem(index).innerText.replace(/\\s+/g, " ").trim()
                ).join("\\n");
                return current && current !== oldText;
            }""",
            arg={"xpath": args.row_xpath, "oldText": old_fingerprint},
            timeout=int(args.timeout * 1000),
        )
        page_number += 1

    return records


def crawl(args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required. Install it with `pip install playwright` and "
            "`playwright install chromium`."
        ) from exc

    if args.min_score < 0:
        raise ValueError("--min-score must be zero or a positive number.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer.")
    if args.sleep < 0:
        raise ValueError("--sleep must be zero or a positive number.")
    categories = args.category or [DEFAULT_CATEGORY]
    all_records: list[dict[str, Any]] = []
    seen_papers: set[tuple[str, str]] = set()

    launch_kwargs: dict[str, Any] = {"headless": True}
    if args.proxy:
        launch_kwargs["proxy"] = {"server": args.proxy}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**launch_kwargs)
        try:
            context = browser.new_context(ignore_https_errors=args.ignore_https_errors)
            page = context.new_page()
            page.set_default_timeout(int(args.timeout * 1000))
            for requested_category in categories:
                page.goto(args.url, wait_until="domcontentloaded", timeout=int(args.timeout * 1000))
                xpath_locator(page, args.category_select_xpath).wait_for(
                    state="visible", timeout=int(args.timeout * 1000)
                )
                for record in crawl_category(page, args, requested_category):
                    key = (
                        normalize_category(record["category"]),
                        normalize_text(record["title"]).casefold(),
                    )
                    if key in seen_papers:
                        continue
                    seen_papers.add(key)
                    all_records.append(record)
                    if args.limit is not None and len(all_records) >= args.limit:
                        return all_records
        finally:
            browser.close()
    return all_records


def write_outputs(records: list[dict[str, Any]], json_path: Path, xlsx_path: Path) -> None:
    json_path.write_text(
        json.dumps({"papers": records}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    columns = ["category", "average_score", "title", "abstract", "url"]
    frame = pd.DataFrame(records, columns=columns)
    frame.columns = ["Category", "Average Score", "Title", "Abstract", "URL"]
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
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
                max_length + 2, 120
            )


def main() -> int:
    args = parse_args()
    if args.timeout <= 0:
        print("--timeout must be a positive number.", file=sys.stderr)
        return 2
    try:
        records = crawl(args)
    except Exception as exc:
        print(f"ICLR crawl failed: {exc}", file=sys.stderr)
        return 1
    write_outputs(records, args.json_output, args.output)
    print(
        f"Done. Wrote {len(records)} papers to {args.json_output} and {args.output}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
