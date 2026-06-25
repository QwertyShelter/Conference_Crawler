# Default command to run the CVPR paper classifier for the first 40 papers.
python cvpr_paper_classifier.py \
    -url https://cvpr.thecvf.com/Conferences/2025/AcceptedPapers \
    -n 40 --proxy http://127.0.0.1:7890

# Command to run the CVPR paper classifier with a specific title selector and proxy settings, and outputting results in Chinese.
python cvpr_paper_classifier.py \
    -url https://openaccess.thecvf.com/CVPR2026?day=all \
    --title-selector "body > div:nth-of-type(3) dl dt a" \
    --proxy http://127.0.0.1:17890 --label-language Chinese \
    --batch-size 40

# Command to run the CVPR paper abstract extractor with proxy settings, outputting results to an Excel file, and filtering based on a provided Excel file.
python cvpr_paper_abstract.py \
    -url "https://openaccess.thecvf.com/CVPR2026?day=all" \
    --proxy http://127.0.0.1:17890 \
    -o cvpr_paper_abstracts.xlsx \
    --sleep 1 --timeout 60 \
    --filter-xlsx result1.xlsx --filter-sheet Sheet1 --filter-range A:A
    