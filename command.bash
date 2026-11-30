# Crawl the first 40 CVPR titles and abstracts, then classify that dataset.
python cvpr_paper_abstract.py \
    -url "https://openaccess.thecvf.com/CVPR2025?day=all" \
    --no-title-filter -n 40 --proxy http://127.0.0.1:7890 \
    -o cvpr_paper_abstracts.xlsx
python cvpr_paper_classifier.py --input cvpr_paper_abstracts.xlsx -n 40

# Crawl CVPR titles and abstracts, then classify using the shared LLM analyzer.
python cvpr_paper_classifier.py \
    -url https://openaccess.thecvf.com/CVPR2026?day=all \
    --title-selector "body > div:nth-of-type(3) dl dt a" \
    --proxy http://127.0.0.1:17890 --label-language Chinese \
    --batch-size 5

# Command to run the CVPR paper abstract extractor with proxy settings, outputting results to an Excel file, and filtering based on a provided Excel file.
python cvpr_paper_abstract.py \
    -url "https://openaccess.thecvf.com/CVPR2026?day=all" \
    --proxy http://127.0.0.1:17890 \
    -o cvpr_paper_abstracts.xlsx \
    --sleep 1 --timeout 60 \
    --filter-xlsx result1.xlsx --filter-sheet Sheet1 --filter-range A:A

# Crawl high-scoring ICLR generative-model papers, then analyze them separately.
python iclr_paper_abstract.py \
    --category "generative models" --min-score 3.0 \
    --output iclr_papers.xlsx --json-output iclr_papers.json
python iclr_paper_classifier.py --input iclr_papers.json

# Keep high-scoring method- and principle-oriented papers in a concise workbook.
python iclr_paper_filter.py \
    --input iclr_papers.xlsx --min-score 3.5 \
    --output iclr_paper_filter.xlsx
