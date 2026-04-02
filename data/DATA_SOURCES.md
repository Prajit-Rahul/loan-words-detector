# Dataset Sources and Rebuild

This project keeps two kinds of datasets:

1. Curated seed datasets (manually curated for prototype behavior)
- `tamil_words_v2.csv`
- `japanese_words_v2.csv`
- `english_words.csv`

2. Expanded internet datasets (large, generated from public sources)
- `tamil_words_internet_v2.csv`
- `japanese_words_internet_v2.csv`

## Public Source URLs
- Tamil frequency list:
  - https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2016/ta/ta_50k.txt
- Tamil lexicon list:
  - https://raw.githubusercontent.com/eymenefealtun/all-words-in-all-languages/main/Tamil/Tamil.txt
- Japanese frequency list:
  - https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2016/ja/ja_50k.txt

## Rebuild Command
From repo root:

```bash
python3 project/scripts/rebuild_public_datasets.py --out-dir project/data --max-tamil 250000
```

This script:
- downloads raw source text directly from the URLs above
- filters words by script and length
- deduplicates while preserving order
- prepends curated v2 words
- writes v2-compatible CSV schema:
  - `word,gloss,pos,concept_id,loan_status`

## Notes
- Expanded datasets are partially weakly-labeled (`loan_status=unknown` for most entries).
- For research-quality evaluation, add curated `gloss`, `concept_id`, and `loan_status` labels.
