"""Utilities for loading, normalizing, and representing word lists.

The pipeline accepts CSV files with a single word column. This module keeps the
loader intentionally forgiving so the prototype can consume the lightweight dummy
datasets in this workspace while still being reusable in a production setting.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

try:  # Optional dependency for richer downstream analysis.
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - pandas is optional in this environment.
    pd = None  # type: ignore[assignment]


_WORD_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LoadedWords:
    """Normalized words loaded from a CSV file."""

    source_path: Path
    words: list[str]
    raw_count: int
    kept_count: int


@dataclass(frozen=True)
class LexiconEntry:
    """Schema-aware lexicon entry used by the v2 pipeline."""

    word: str
    normalized_word: str
    gloss: str
    pos: str
    concept_id: str
    loan_status: str
    source_path: Path


class MiniDataFrame:
    """A lightweight DataFrame-like object used when pandas is unavailable.

    It intentionally implements only the small surface area the pipeline needs:
    CSV export, sorting, length/shape, and record conversion.
    """

    def __init__(self, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
        self.rows = [dict(row) for row in rows]
        if columns is None:
            self.columns = list(rows[0].keys()) if rows else []
        else:
            self.columns = list(columns)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows), len(self.columns)

    def head(self, n: int = 5) -> "MiniDataFrame":
        return MiniDataFrame(self.rows[:n], columns=self.columns)

    def sort_values(self, by: str, ascending: bool = True) -> "MiniDataFrame":
        return MiniDataFrame(
            sorted(self.rows, key=lambda row: row.get(by, 0.0), reverse=not ascending),
            columns=self.columns,
        )

    def to_dicts(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.rows]

    def to_csv(self, path: str | Path, index: bool = False) -> None:
        del index
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({column: row.get(column, "") for column in self.columns})

    def __repr__(self) -> str:
        preview = self.rows[:5]
        return f"MiniDataFrame(rows={len(self.rows)}, columns={self.columns}, preview={preview})"


def normalize_text(text: object) -> str:
    """Normalize text for comparison and deduplication.

    The function applies Unicode NFKC normalization, lowercases the value, then
    removes punctuation, symbols, and whitespace while preserving letters,
    marks, and numbers from any script.
    """

    normalized = unicodedata.normalize("NFKC", str(text)).strip().lower()
    pieces: list[str] = []
    for char in normalized:
        category = unicodedata.category(char)
        if category.startswith(("L", "M", "N")):
            pieces.append(char)
        elif char.isspace():
            continue
        else:
            # Drop punctuation and symbols while preserving the script content.
            continue
    return _WORD_RE.sub("", "".join(pieces))


def _first_non_empty_value(row: dict[str, Any], preferred_column: str | None = None) -> str:
    if preferred_column and preferred_column in row and str(row[preferred_column]).strip():
        return str(row[preferred_column])
    if preferred_column and preferred_column not in row:
        raise KeyError(f"Column '{preferred_column}' not found in CSV header.")
    for value in row.values():
        if str(value).strip():
            return str(value)
    return ""


def load_words(csv_path: str | Path, *, column: str | None = None, min_length: int = 3) -> LoadedWords:
    """Load a CSV file and return a normalized, deduplicated word list."""

    source_path = Path(csv_path)
    if not source_path.exists():
        raise FileNotFoundError(f"CSV file not found: {source_path}")

    raw_words: list[str] = []
    with source_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{source_path}' must include a header row.")
        for row in reader:
            raw_words.append(_first_non_empty_value(row, column))

    seen: set[str] = set()
    normalized_words: list[str] = []
    for raw_word in raw_words:
        cleaned = normalize_text(raw_word)
        if len(cleaned) < min_length:
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        normalized_words.append(cleaned)

    return LoadedWords(
        source_path=source_path,
        words=normalized_words,
        raw_count=len(raw_words),
        kept_count=len(normalized_words),
    )


def load_lexicon_entries(
    csv_path: str | Path,
    *,
    word_column: str = "word",
    gloss_column: str = "gloss",
    pos_column: str = "pos",
    concept_column: str = "concept_id",
    loan_status_column: str = "loan_status",
    min_length: int = 2,
) -> list[LexiconEntry]:
    """Load a metadata-rich lexicon for v2 mode.

    Required: word column.
    Optional columns are read when present and normalized to lowercase strings.
    """

    source_path = Path(csv_path)
    if not source_path.exists():
        raise FileNotFoundError(f"CSV file not found: {source_path}")

    entries: list[LexiconEntry] = []
    seen_words: set[str] = set()
    with source_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{source_path}' must include a header row.")
        if word_column not in reader.fieldnames:
            raise KeyError(f"CSV file '{source_path}' must include column '{word_column}'.")

        has_gloss = gloss_column in reader.fieldnames
        has_pos = pos_column in reader.fieldnames
        has_concept = concept_column in reader.fieldnames
        has_loan_status = loan_status_column in reader.fieldnames

        for row in reader:
            raw_word = str(row.get(word_column, "")).strip()
            normalized = normalize_text(raw_word)
            if len(normalized) < min_length:
                continue
            if normalized in seen_words:
                continue
            seen_words.add(normalized)

            gloss_value = str(row.get(gloss_column, "")).strip().lower() if has_gloss else ""
            pos_value = str(row.get(pos_column, "")).strip().lower() if has_pos else ""
            concept_value = str(row.get(concept_column, "")).strip().lower() if has_concept else ""
            loan_status_value = str(row.get(loan_status_column, "")).strip().lower() if has_loan_status else ""

            entries.append(
                LexiconEntry(
                    word=raw_word,
                    normalized_word=normalized,
                    gloss=gloss_value,
                    pos=pos_value,
                    concept_id=concept_value,
                    loan_status=loan_status_value,
                    source_path=source_path,
                )
            )
    return entries


def words_to_dataframe(rows: Sequence[dict[str, Any]]) -> Any:
    """Create either a pandas.DataFrame or a MiniDataFrame."""

    if pd is not None:
        return pd.DataFrame(list(rows))
    return MiniDataFrame(list(rows))


def save_dataframe(frame: Any, output_path: str | Path) -> None:
    """Persist a DataFrame-like object to CSV."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if pd is not None and hasattr(frame, "to_csv") and frame.__class__.__module__.startswith("pandas"):
        frame.to_csv(destination, index=False)
        return
    if hasattr(frame, "to_csv"):
        frame.to_csv(destination, index=False)
        return
    raise TypeError("Unsupported frame type; expected pandas.DataFrame or MiniDataFrame.")


def frame_to_records(frame: Any) -> list[dict[str, Any]]:
    """Convert a DataFrame-like object into a list of dictionaries."""

    if pd is not None and hasattr(frame, "to_dict") and frame.__class__.__module__.startswith("pandas"):
        return list(frame.to_dict(orient="records"))
    if hasattr(frame, "to_dicts"):
        return list(frame.to_dicts())
    if isinstance(frame, Iterable):
        return [dict(row) for row in frame]
    raise TypeError("Unsupported frame type; expected pandas.DataFrame or MiniDataFrame.")
