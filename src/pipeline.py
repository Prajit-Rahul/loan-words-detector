"""Loanword detection pipeline.

The pipeline loads Tamil and Japanese word lists, transliterates both languages
into a comparable phonetic space, constructs compact semantic embeddings, and
scores candidate pairs with a configurable weighted combination.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data_loader import frame_to_records, load_words, save_dataframe, words_to_dataframe
from .english_filter import english_likeness, katakana_ratio, load_english_words
from .phonetics import PhoneticResult, PhoneticTranscriber
from .scoring import ScoreConfig, apply_english_penalty, combine_scores
from .similarity import SubwordEmbeddingModel, levenshtein_similarity


@dataclass(frozen=True)
class WordEntry:
    """Prepared word with all derived representations."""

    word: str
    phonetic: str
    bucket: str


@dataclass(frozen=True)
class PipelineSummary:
    tamil_words: int
    japanese_words: int
    candidate_pairs: int
    scored_pairs: int
    threshold_pairs: int
    top_pairs: list[dict[str, Any]]


@dataclass(frozen=True)
class PipelineOutput:
    results: Any
    summary: PipelineSummary


class LoanwordDetectionPipeline:
    """End-to-end Tamil-Japanese loanword detection engine."""

    def __init__(self, score_config: ScoreConfig | None = None) -> None:
        self.score_config = score_config or ScoreConfig()
        self.transcriber = PhoneticTranscriber()
        self.embedder = SubwordEmbeddingModel()

    def run(
        self,
        tamil_csv: str | Path,
        japanese_csv: str | Path,
        *,
        top_n: int = 20,
        print_top_k: int = 20,
        pretrained_embeddings: str | Path | None = None,
        english_csv: str | Path | None = None,
        exclude_english_loans: bool = False,
        english_shared_cutoff: float = 0.35,
        katakana_cutoff: float = 0.6,
        exclude_katakana_words: bool = False,
    ) -> PipelineOutput:
        tamil_words = load_words(tamil_csv)
        japanese_words = load_words(japanese_csv)

        tamil_entries = self._prepare_entries(tamil_words.words, language="ta")
        japanese_entries = self._prepare_entries(japanese_words.words, language="ja")

        corpus = [entry.phonetic for entry in tamil_entries + japanese_entries]
        self.embedder.fit(corpus)
        if pretrained_embeddings is not None:
            self.embedder.load_pretrained(pretrained_embeddings)
        english_words = load_english_words(english_csv)
        japanese_bucket_index = self._build_bucket_index(japanese_entries)
        japanese_length_index = self._build_length_index(japanese_entries)
        tamil_english_scores = {entry.word: english_likeness(entry.phonetic, english_words) for entry in tamil_entries}
        japanese_english_scores = {entry.word: english_likeness(entry.phonetic, english_words) for entry in japanese_entries}
        japanese_katakana_ratios = {entry.word: katakana_ratio(entry.word) for entry in japanese_entries}

        scored_rows: list[dict[str, Any]] = []
        candidate_total = 0
        for tamil_entry in tamil_entries:
            candidate_indices = self._candidate_indices(tamil_entry, japanese_entries, japanese_bucket_index, japanese_length_index)
            candidate_total += len(candidate_indices)
            right_phonetics = [japanese_entries[index].phonetic for index in candidate_indices]
            semantic_scores = self.embedder.batch_cosine_similarity(tamil_entry.phonetic, right_phonetics)
            for index, semantic_score in zip(candidate_indices, semantic_scores):
                japanese_entry = japanese_entries[index]
                phonetic_score = levenshtein_similarity(tamil_entry.phonetic, japanese_entry.phonetic)
                base_score = combine_scores(phonetic_score, semantic_score, self.score_config)
                english_shared_score = min(
                    tamil_english_scores.get(tamil_entry.word, 0.0),
                    japanese_english_scores.get(japanese_entry.word, 0.0),
                )
                kata_ratio = japanese_katakana_ratios.get(japanese_entry.word, 0.0)
                if exclude_katakana_words and kata_ratio >= katakana_cutoff:
                    continue
                if exclude_english_loans and english_shared_score >= english_shared_cutoff and kata_ratio >= katakana_cutoff:
                    continue
                final_score = apply_english_penalty(
                    base_score,
                    english_shared_score=english_shared_score,
                    katakana_ratio=kata_ratio,
                    config=self.score_config,
                )
                scored_rows.append(
                    {
                        "tamil_word": tamil_entry.word,
                        "japanese_word": japanese_entry.word,
                        "phonetic_score": round(float(phonetic_score), 6),
                        "semantic_score": round(float(semantic_score), 6),
                        "english_shared_score": round(float(english_shared_score), 6),
                        "final_score": round(float(final_score), 6),
                    }
                )

        frame = words_to_dataframe(scored_rows)
        if hasattr(frame, "sort_values"):
            frame = frame.sort_values(by="final_score", ascending=False)

        records = frame_to_records(frame)
        threshold_pairs = [row for row in records if float(row["final_score"]) >= self.score_config.threshold]
        top_pairs = self._top_pairs_by_tamil(records, top_n=top_n)
        summary = PipelineSummary(
            tamil_words=len(tamil_entries),
            japanese_words=len(japanese_entries),
            candidate_pairs=candidate_total,
            scored_pairs=len(records),
            threshold_pairs=len(threshold_pairs),
            top_pairs=top_pairs[:print_top_k],
        )
        return PipelineOutput(results=frame, summary=summary)

    def save_results(self, output: PipelineOutput, output_csv: str | Path) -> None:
        save_dataframe(output.results, output_csv)

    def _prepare_entries(self, words: list[str], *, language: str) -> list[WordEntry]:
        entries: list[WordEntry] = []
        for word in words:
            phonetic: PhoneticResult = self.transcriber.to_phonetic(word, language)
            entries.append(WordEntry(word=word, phonetic=phonetic.phonetic, bucket=phonetic.bucket))
        return entries

    @staticmethod
    def _build_bucket_index(entries: list[WordEntry]) -> dict[str, list[int]]:
        index: dict[str, list[int]] = {}
        for position, entry in enumerate(entries):
            index.setdefault(entry.bucket, []).append(position)
        return index

    @staticmethod
    def _build_length_index(entries: list[WordEntry]) -> dict[int, list[int]]:
        index: dict[int, list[int]] = {}
        for position, entry in enumerate(entries):
            index.setdefault(len(entry.phonetic), []).append(position)
        return index

    def _candidate_indices(
        self,
        tamil_entry: WordEntry,
        japanese_entries: list[WordEntry],
        bucket_index: dict[str, list[int]],
        length_index: dict[int, list[int]],
    ) -> list[int]:
        candidates: set[int] = set()
        if tamil_entry.bucket:
            candidates.update(bucket_index.get(tamil_entry.bucket, []))
            candidates.update(bucket_index.get(tamil_entry.bucket[:4], []))
            candidates.update(bucket_index.get(tamil_entry.bucket[:3], []))

        length = len(tamil_entry.phonetic)
        for bucket_length in range(max(1, length - 2), length + 3):
            candidates.update(length_index.get(bucket_length, []))

        # Small corpora are handled exhaustively; larger corpora keep the
        # coarse buckets while still guaranteeing some recall.
        if len(japanese_entries) <= 12 or len(candidates) < max(4, len(japanese_entries) // 2):
            candidates.update(range(len(japanese_entries)))

        return sorted(candidates)

    @staticmethod
    def _top_pairs_by_tamil(records: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            grouped.setdefault(str(record["tamil_word"]), []).append(record)
        top_rows: list[dict[str, Any]] = []
        for tamil_word in sorted(grouped):
            top_rows.extend(sorted(grouped[tamil_word], key=lambda row: float(row["final_score"]), reverse=True)[:top_n])
        return top_rows
