#!/usr/bin/env python3
"""Rebuild expanded Tamil/Japanese datasets from public internet sources.

This script downloads raw word lists, normalizes/filter words by script, and
writes v2-compatible CSVs used by the pipeline:
- project/data/tamil_words_internet_v2.csv
- project/data/japanese_words_internet_v2.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import urllib.request
from pathlib import Path

TAMIL_FREQ_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2016/ta/ta_50k.txt"
TAMIL_WORDS_URL = "https://raw.githubusercontent.com/eymenefealtun/all-words-in-all-languages/main/Tamil/Tamil.txt"
JAPANESE_FREQ_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2016/ja/ja_50k.txt"


def is_tamil(word: str) -> bool:
    return any("\u0b80" <= ch <= "\u0bff" for ch in word)


def is_japanese(word: str) -> bool:
    return any(("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") for ch in word)


def download_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:  # nosec - trusted public source URLs only
        return response.read().decode("utf-8", errors="ignore")


def parse_frequency_lines(text: str, script_check) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        word = parts[0].strip()
        if len(word) < 2 or not script_check(word):
            continue
        if word in seen:
            continue
        seen.add(word)
        words.append(word)
    return words


def parse_comma_words(text: str, script_check) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for token in re.split(r"[\s,]+", text):
        word = token.strip()
        if len(word) < 2 or not script_check(word):
            continue
        if word in seen:
            continue
        seen.add(word)
        words.append(word)
    return words


def write_dataset(path: Path, words: list[str], loan_status: str = "unknown") -> None:
    fields = ["word", "gloss", "pos", "concept_id", "loan_status"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for word in words:
            writer.writerow({"word": word, "gloss": "", "pos": "", "concept_id": "", "loan_status": loan_status})


def load_existing_words(path: Path) -> list[str]:
    if not path.exists():
        return []
    rows: list[str] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            word = str(row.get("word", "")).strip()
            if word:
                rows.append(word)
    return rows


def dedupe_keep_order(words: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for word in words:
        if word in seen:
            continue
        seen.add(word)
        result.append(word)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild expanded internet datasets for v2.")
    parser.add_argument("--out-dir", default="project/data", help="Output data directory.")
    parser.add_argument("--max-tamil", type=int, default=250000, help="Max Tamil words to keep.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    tamil_out = out_dir / "tamil_words_internet_v2.csv"
    japanese_out = out_dir / "japanese_words_internet_v2.csv"

    print("Downloading sources...")
    ta_freq_text = download_text(TAMIL_FREQ_URL)
    ta_words_text = download_text(TAMIL_WORDS_URL)
    ja_freq_text = download_text(JAPANESE_FREQ_URL)

    print("Parsing Tamil sources...")
    ta_freq_words = parse_frequency_lines(ta_freq_text, is_tamil)
    ta_extra_words = parse_comma_words(ta_words_text, is_tamil)

    print("Parsing Japanese sources...")
    ja_freq_words = parse_frequency_lines(ja_freq_text, is_japanese)

    curated_ta = load_existing_words(out_dir / "tamil_words_v2.csv")
    curated_ja = load_existing_words(out_dir / "japanese_words_v2.csv")

    tamil_words = dedupe_keep_order(curated_ta + ta_freq_words + ta_extra_words)
    if args.max_tamil > 0:
        tamil_words = tamil_words[: args.max_tamil]

    japanese_words = dedupe_keep_order(curated_ja + ja_freq_words)

    write_dataset(tamil_out, tamil_words)
    write_dataset(japanese_out, japanese_words)

    print(f"Wrote {tamil_out} with {len(tamil_words)} words")
    print(f"Wrote {japanese_out} with {len(japanese_words)} words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
