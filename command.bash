python cvpr_paper_classifier.py \
    -url https://cvpr.thecvf.com/Conferences/2025/AcceptedPapers \
    -n 40 --proxy http://127.0.0.1:7890

python cvpr_paper_classifier.py \
    -url https://openaccess.thecvf.com/CVPR2026?day=all \
    --title-selector "body > div:nth-of-type(3) dl dt a" \
    --proxy http://127.0.0.1:17890 --label-language Chinese \
    --batch-size 40

python cvpr_paper_abstract.py \
    -url "https://openaccess.thecvf.com/CVPR2026?day=all" \
    --proxy http://127.0.0.1:17890 \
    -o cvpr_paper_abstracts.xlsx