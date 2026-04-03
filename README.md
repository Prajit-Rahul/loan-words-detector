# Tamil-Japanese Loanword Detector

This workspace contains a production-oriented Python prototype for detecting likely loanword pairs between Tamil and Japanese word lists.

It now supports two modes:
- `v1`: baseline scoring on plain word lists.
- `v2` (default): schema-aware scoring with weighted phonetic distance, semantic backend switching, split evaluation (`known_loan` vs `non_loan`), and stricter non-English filtering defaults.

## Keywords

`nlp`, `computational-linguistics`, `loanword-detection`, `tamil`, `japanese`, `phonetics`, `semantic-similarity`, `cross-lingual`, `etymology`, `language-technology`

## Recruiter Snapshot

- End-to-end NLP pipeline design (data ingestion, feature engineering, ranking, evaluation).
- Cross-lingual linguistic modeling (Tamil + Japanese phonetic/semantic matching).
- Production-minded engineering (modular architecture, tests, reproducibility scripts, GitHub-ready packaging).
- Scalable experimentation workflow (curated + internet-scale datasets, tunable scoring and filters).

## What it does

- Loads Tamil and Japanese CSV word lists.
- Normalizes text with Unicode NFKC, lowercase conversion, punctuation removal, deduplication, and minimum-length filtering.
- Converts both languages to comparable phonetic forms using language-aware transliteration.
- Scores pairs with two signals:
  - phonetic similarity using normalized Levenshtein distance
  - embedding similarity using a subword vector space with cosine similarity
- Applies an English-origin penalty to reduce false positives where both words are likely independent English borrowings.
- Combines the scores with configurable weights, defaulting to `0.6 / 0.4` (phonetic/semantic).
- Writes a ranked `results.csv` with:
  - `tamil_word`
  - `japanese_word`
  - `phonetic_score`
  - `semantic_score`
  - `english_shared_score`
  - `final_score`

## Files

- `project/main.py` - CLI entry point.
- `project/.gitignore` - GitHub-safe ignore rules for generated outputs/caches.
- `project/src/data_loader.py` - CSV loading, normalization, and DataFrame fallback.
- `project/src/phonetics.py` - Tamil and Japanese transliteration.
- `project/src/similarity.py` - Levenshtein and embedding similarity.
- `project/src/scoring.py` - weighted score combination.
- `project/src/pipeline.py` - end-to-end detection pipeline.
- `project/data/tamil_words.csv` - dummy Tamil dataset.
- `project/data/japanese_words.csv` - dummy Japanese dataset.
- `project/data/english_words.csv` - English lexicon used for borrowing penalties.
- `project/data/tamil_words_v2.csv` - v2 sample Tamil lexicon with metadata.
- `project/data/japanese_words_v2.csv` - v2 sample Japanese lexicon with metadata.
- `project/data/tamil_words_internet_v2.csv` - expanded Tamil lexicon downloaded/merged from public internet sources.
- `project/data/japanese_words_internet_v2.csv` - expanded Japanese lexicon downloaded from public internet sources.
- `project/data/DATA_SOURCES.md` - source URLs and dataset rebuild instructions.
- `project/scripts/rebuild_public_datasets.py` - script to regenerate internet datasets.
- `project/docs/KT_REPORT.md` - project knowledge-transfer handoff report.
- `project/requirements.txt` - runtime dependencies.

## Requirements

The code runs end-to-end with a pure-Python fallback path in minimal environments, but the following packages are listed for the full production setup:

```bash
pip install -r project/requirements.txt
```

Optional acceleration/backends used when present:

- `pandas` for real DataFrame output
- `scikit-learn` for vectorized cosine similarity
- `python-Levenshtein` for faster edit distance
- `gensim` for loading pretrained `.vec/.txt/.bin` embeddings (including fastText-style vectors)
- `epitran` or `phonemizer` for improved transliteration

## Run

Use the requested smoke-test command from the repository root:

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --output-csv project/results.csv \
  --english-csv project/data/english_words.csv \
  --top-n 5 \
  --print-top-k 20
```

Run v2 mode with metadata-aware scoring (v2 is the default mode):

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words_v2.csv \
  --japanese-csv project/data/japanese_words_v2.csv \
  --english-csv project/data/english_words.csv \
  --semantic-backend hybrid_subword \
  --output-csv project/results.csv \
  --top-n 5 \
  --print-top-k 20
```

Run with large internet datasets:

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words_internet_v2.csv \
  --japanese-csv project/data/japanese_words_internet_v2.csv \
  --english-csv project/data/english_words.csv \
  --output-csv project/results_v2_internet.csv \
  --top-n 5 \
  --print-top-k 20
```

Internet dataset sources used in this workspace:
- Tamil frequency list: `https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2016/ta/ta_50k.txt`
- Tamil word list: `https://raw.githubusercontent.com/eymenefealtun/all-words-in-all-languages/main/Tamil/Tamil.txt`
- Japanese frequency list: `https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2016/ja/ja_50k.txt`

Rebuild internet datasets from source URLs:

```bash
python3 project/scripts/rebuild_public_datasets.py --out-dir project/data --max-tamil 250000
```

Publish to GitHub with repository topics/keywords:

```bash
bash project/scripts/publish_github.sh loan-words-detector public
```

Default strictness for non-English discovery:
- `--exclude-english-loans` enabled
- `--exclude-katakana-words` disabled
- `--remove-english-loan-words` enabled
- `--english-word-cutoff 0.38`
- `--english-shared-cutoff 0.28`
- `--katakana-cutoff 0.4`
- `--english-penalty-weight 0.75`
- `--katakana-penalty-weight 0.2`
- `--threshold 0.55`

You can relax the defaults if needed:

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words_v2.csv \
  --japanese-csv project/data/japanese_words_v2.csv \
  --english-csv project/data/english_words.csv \
  --no-exclude-english-loans \
  --no-remove-english-loan-words \
  --threshold 0.45 \
  --output-csv project/results_v2_relaxed.csv
```

You can also tune the score weights:

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --output-csv project/results.csv \
  --english-csv project/data/english_words.csv \
  --phonetic-weight 0.6 \
  --semantic-weight 0.4
```

You can tune/disable English-loanword suppression:

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --output-csv project/results.csv \
  --english-csv project/data/english_words.csv \
  --english-penalty-weight 0.7 \
  --katakana-penalty-weight 0.25
```

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --output-csv project/results.csv \
  --disable-english-penalty
```

Hard-filter English-like katakana borrowings (instead of only downweighting):

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --english-csv project/data/english_words.csv \
  --output-csv project/results.csv \
  --exclude-english-loans \
  --english-shared-cutoff 0.35 \
  --katakana-cutoff 0.6
```

For maximum suppression of modern English gairaigo in Japanese, also exclude katakana-heavy entries:

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --english-csv project/data/english_words.csv \
  --output-csv project/results.csv \
  --exclude-katakana-words \
  --katakana-cutoff 0.6
```

Use optional pretrained embeddings (recommended for better semantic signal):

```bash
python3 project/main.py \
  --tamil-csv project/data/tamil_words.csv \
  --japanese-csv project/data/japanese_words.csv \
  --output-csv project/results.csv \
  --pretrained-embeddings /path/to/pretrained.vec
```

## Design notes

- Candidate generation uses phonetic buckets and length buckets, with exhaustive fallback for small corpora. This keeps the prototype simple for small datasets while leaving room for larger-scale indexing later.
- The embedding model is based on phonetic subword features so Tamil and Japanese words share the same vector space.
- If optional packages are not installed, the prototype falls back to deterministic pure-Python implementations so the smoke test still succeeds.

## Output interpretation

Higher `final_score` values indicate stronger candidate loanword matches. A threshold filter is included in the CLI summary to highlight the most promising pairs.
