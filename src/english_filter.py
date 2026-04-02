"""Utilities to reduce false positives caused by shared English borrowings."""

from __future__ import annotations

import csv
import unicodedata
from pathlib import Path

from .similarity import levenshtein_similarity

DEFAULT_ENGLISH_WORDS: tuple[str, ...] = (
    "radio",
    "hotel",
    "taxi",
    "bus",
    "coffee",
    "camera",
    "computer",
    "station",
    "doctor",
    "school",
    "television",
    "video",
    "museum",
    "magic",
    "chocolate",
    "internet",
    "phone",
    "bank",
    "train",
    "ticket",
    "club",
    "music",
    "film",
    "card",
    "sport",
)


def load_english_words(csv_path: str | Path | None = None) -> list[str]:
    """Load English words from CSV, or return a default high-frequency loan list."""

    if csv_path is None:
        return list(DEFAULT_ENGLISH_WORDS)
    source = Path(csv_path)
    if not source.exists():
        return list(DEFAULT_ENGLISH_WORDS)
    words: list[str] = []
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return list(DEFAULT_ENGLISH_WORDS)
        field = "word" if "word" in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            value = str(row.get(field, "")).strip().lower()
            if value:
                words.append(value)
    if not words:
        return list(DEFAULT_ENGLISH_WORDS)
    return sorted(set(words))


def english_likeness(word_phonetic: str, english_words: list[str]) -> float:
    """Return max normalized Levenshtein similarity to an English list."""

    if not word_phonetic or not english_words:
        return 0.0
    return max(levenshtein_similarity(word_phonetic, english_word) for english_word in english_words)


def katakana_ratio(text: str) -> float:
    """Approximate how much a Japanese surface form is katakana."""

    if not text:
        return 0.0
    normalized = unicodedata.normalize("NFKC", text)
    katakana_chars = 0
    counted = 0
    for char in normalized:
        if char.isspace():
            continue
        counted += 1
        codepoint = ord(char)
        if 0x30A0 <= codepoint <= 0x30FF:
            katakana_chars += 1
    if counted == 0:
        return 0.0
    return katakana_chars / counted

