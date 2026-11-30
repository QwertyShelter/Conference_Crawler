# Conference Crawler

Try to crawl and statistics all papers on cvpr conference.

The CVPR and ICLR analysis scripts read LiteLLM settings from `.env`:
```cmd
LITELLM_API_KEY = Your LLM API key
LITELLM_MODEL = Your LiteLLM model name, for example gpt-5.5
LITELLM_BASE_URL = Your LLM base url
LITELLM_WIRE_API = Your LLM wire API
LITELLM_REASONING_EFFORT = Reasoning effort sent with the Responses API request
LITELLM_DISABLE_RESPONSE_STORAGE = Whether to set Responses API store=false, bool value
```

`LITELLM_DISABLE_RESPONSE_STORAGE` accepts `true`/`false` (also `1`, `yes`, or
`on` for true). It affects requests using `LITELLM_WIRE_API=responses`; the
classifier's local JSON cache is controlled separately by `--cache` and `--no-cache`.

Specific usage can be found in command.bash

The crawler and analyzer require `tqdm` for their progress bars:

```bash
pip install tqdm
```

## CVPR

`cvpr_paper_classifier.py` classifies papers from their titles and abstracts. It
can crawl a linked paper list directly or read the XLSX/JSON output of a crawler:

```bash
python cvpr_paper_abstract.py --url "https://openaccess.thecvf.com/CVPR2026?day=all" \
    --no-title-filter --output cvpr_paper_abstracts.xlsx
python cvpr_paper_classifier.py --input cvpr_paper_abstracts.xlsx
```

## ICLR

Install Playwright and Chromium before crawling the interactive ICLR page:

```bash
pip install playwright tqdm
playwright install chromium
```

The crawler defaults to the `generative models` category and average score 3.0.
Repeat `--category` to collect multiple categories. It writes JSON for analysis
and XLSX for inspection:

```bash
python iclr_paper_abstract.py --category "generative models" --min-score 3.0
python iclr_paper_classifier.py --input iclr_papers.json
```

ICLR analysis treats the selected category as fixed metadata and predicts only
`subdirection` and `method` from the title and abstract. The conference-specific
prompts are defined in each classifier script.

## ICLR paper filter

`iclr_paper_filter.py` reads the ICLR crawler workbook, keeps papers with an
average score of at least 3.5, and analyzes title/abstract contributions using
the shared LLM layer. Its output contains only `方法型` and `原理性` papers;
application-focused papers are excluded. The prompt is editable in
`build_filter_prompt`.

```bash
python iclr_paper_filter.py --input iclr_papers.xlsx --min-score 3.5
```
