"""V2 pipeline with richer schema ingestion and evaluation splits."""

from __future__ import annotations

import csv
import heapq
import multiprocessing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore[assignment]

from .alignment import alignment_similarity
from .data_loader import LexiconEntry, frame_to_records, load_lexicon_entries, save_dataframe, words_to_dataframe
from .english_filter import english_likeness, katakana_ratio, load_english_words
from .phonetics import PhoneticResult, PhoneticTranscriber
from .scoring import ScoreConfig, apply_english_penalty, combine_scores
from .similarity import (
    SemanticScorer,
    ngram_jaccard,
    panphon_similarity,
    weighted_phonetic_similarity,
)


@dataclass(frozen=True)
class V2WordEntry:
    lexicon: LexiconEntry
    phonetic: str
    bucket: str
    semantic_text: str
    ipa: str = ""  # IPA representation when available


@dataclass(frozen=True)
class V2Summary:
    tamil_words: int
    japanese_words: int
    candidate_pairs: int
    scored_pairs: int
    threshold_pairs: int
    top_pairs: list[dict[str, Any]]
    eval_split: dict[str, float | int]


@dataclass(frozen=True)
class V2Output:
    results: Any
    summary: V2Summary


class LoanwordDetectionPipelineV2:
    """Production-oriented v2 pipeline with schema support and split evaluation."""

    def __init__(self, score_config: ScoreConfig | None = None) -> None:
        self.score_config = score_config or ScoreConfig()
        self.transcriber = PhoneticTranscriber()

    # ── Phonetic method dispatch ──────────────────────────────────────

    @staticmethod
    def _compute_phonetic_score(
        tamil_entry: V2WordEntry,
        japanese_entry: V2WordEntry,
        method: str,
    ) -> float:
        """Compute phonetic similarity using the selected method."""
        method = (method or "weighted").lower()
        if method == "panphon" and tamil_entry.ipa and japanese_entry.ipa:
            return panphon_similarity(tamil_entry.ipa, japanese_entry.ipa)
        if method == "alignment":
            return alignment_similarity(
                tamil_entry.phonetic, japanese_entry.phonetic,
                gap_open=-1.0, gap_extend=-0.3,
            )
        # Default: weighted phoneme-class edit distance
        return weighted_phonetic_similarity(tamil_entry.phonetic, japanese_entry.phonetic)

    def run(
        self,
        tamil_csv: str | Path,
        japanese_csv: str | Path,
        *,
        top_n: int = 20,
        print_top_k: int = 20,
        semantic_backend: str = "hybrid_subword",
        pretrained_embeddings: str | Path | None = None,
        english_csv: str | Path | None = None,
        exclude_english_loans: bool = True,
        english_shared_cutoff: float = 0.28,
        katakana_cutoff: float = 0.4,
        exclude_katakana_words: bool = False,
        remove_english_loan_words: bool = True,
        english_word_cutoff: float = 0.38,
        phonetic_method: str = "weighted",
        ngram_cutoff: float = 0.05,
        workers: int = 1,
    ) -> V2Output:
        tamil_lexicon = load_lexicon_entries(tamil_csv)
        japanese_lexicon = load_lexicon_entries(japanese_csv)

        tamil_entries = self._prepare_entries(tamil_lexicon, language="ta", semantic_backend=semantic_backend)
        japanese_entries = self._prepare_entries(japanese_lexicon, language="ja", semantic_backend=semantic_backend)

        scorer = SemanticScorer(backend=semantic_backend, pretrained_embeddings=pretrained_embeddings)
        english_words = load_english_words(english_csv)
        tamil_english_scores = {entry.lexicon.normalized_word: english_likeness(entry.phonetic, english_words) for entry in tamil_entries}
        japanese_english_scores = {entry.lexicon.normalized_word: english_likeness(entry.phonetic, english_words) for entry in japanese_entries}
        japanese_katakana_ratios_all = {entry.lexicon.normalized_word: katakana_ratio(entry.lexicon.word) for entry in japanese_entries}
        if remove_english_loan_words:
            tamil_entries = [
                entry
                for entry in tamil_entries
                if not (
                    tamil_english_scores.get(entry.lexicon.normalized_word, 0.0) >= english_word_cutoff
                    and entry.lexicon.loan_status in {"loan", "known_loan"}
                )
            ]
            japanese_entries = [
                entry
                for entry in japanese_entries
                if not (
                    japanese_english_scores.get(entry.lexicon.normalized_word, 0.0) >= english_word_cutoff
                    and (
                        entry.lexicon.loan_status in {"loan", "known_loan"}
                        or japanese_katakana_ratios_all.get(entry.lexicon.normalized_word, 0.0) >= katakana_cutoff
                    )
                )
            ]
            tamil_english_scores = {entry.lexicon.normalized_word: tamil_english_scores[entry.lexicon.normalized_word] for entry in tamil_entries}
            japanese_english_scores = {
                entry.lexicon.normalized_word: japanese_english_scores[entry.lexicon.normalized_word] for entry in japanese_entries
            }

        if not tamil_entries or not japanese_entries:
            empty_frame = words_to_dataframe([])
            summary = V2Summary(
                tamil_words=len(tamil_entries),
                japanese_words=len(japanese_entries),
                candidate_pairs=0,
                scored_pairs=0,
                threshold_pairs=0,
                top_pairs=[],
                eval_split={
                    "known_loan_pairs": 0,
                    "non_loan_pairs": 0,
                    "unknown_pairs": 0,
                    "known_loan_positive_pairs": 0,
                    "non_loan_positive_pairs": 0,
                    "known_loan_top1_hit_rate": 0.0,
                    "non_loan_top1_hit_rate": 0.0,
                    "unknown_top1_hit_rate": 0.0,
                    "evaluated_top_n": top_n,
                },
            )
            return V2Output(results=empty_frame, summary=summary)

        scorer.fit([entry.semantic_text for entry in tamil_entries + japanese_entries])
        japanese_katakana_ratios = {
            entry.lexicon.normalized_word: japanese_katakana_ratios_all.get(entry.lexicon.normalized_word, 0.0)
            for entry in japanese_entries
        }

        japanese_bucket_index = self._build_bucket_index(japanese_entries)
        japanese_length_index = self._build_length_index(japanese_entries)

        # Pre-compute n-gram sets for all entries (used for fast pre-filtering)
        tamil_ngram_sets = {i: _ngram_set_for(entry.phonetic) for i, entry in enumerate(tamil_entries)}
        japanese_ngram_sets = {i: _ngram_set_for(entry.phonetic) for i, entry in enumerate(japanese_entries)}

        # Pre-transform ALL Japanese words into a single matrix once.
        # This is critical for full-scale runs: avoids O(N×M) per-word re-transforms.
        japanese_semantic_texts = [e.semantic_text for e in japanese_entries]
        japanese_matrix = scorer.model.transform_batch_matrix(japanese_semantic_texts)

        # Build per-tamil-word task arguments
        effective_workers = workers
        if effective_workers == 0:
            effective_workers = multiprocessing.cpu_count() or 1

        scored_rows: list[dict[str, Any]] = []
        candidate_total = 0

        # Progress wrapper
        tamil_iter: Any = enumerate(tamil_entries)
        if tqdm is not None and len(tamil_entries) > 50:
            tamil_iter = tqdm(list(tamil_iter), desc="Scoring", unit="word")

        for tamil_idx, tamil_entry in tamil_iter:
            candidate_indices = self._candidate_indices(
                tamil_entry, japanese_entries, japanese_bucket_index, japanese_length_index,
            )
            # N-gram pre-filter: eliminate candidates with no phonetic overlap
            if ngram_cutoff > 0 and len(candidate_indices) > 10:
                tamil_ngrams = tamil_ngram_sets[tamil_idx]
                candidate_indices = [
                    idx for idx in candidate_indices
                    if _ngram_jaccard_precomputed(tamil_ngrams, japanese_ngram_sets[idx]) >= ngram_cutoff
                ]

            candidate_total += len(candidate_indices)
            # Use pre-computed Japanese matrix — only transform left (Tamil) word
            semantic_scores = scorer.batch_similarity_with_matrix(
                tamil_entry.semantic_text,
                japanese_matrix,
                candidate_indices,
            )

            # Keep only top-N per Tamil word using a min-heap
            # This bounds memory to O(tamil_words × top_n) instead of O(tamil × japanese)
            tamil_heap: list[tuple[float, int, dict[str, Any]]] = []
            _counter = 0  # tiebreaker so heap never compares dicts
            for idx, semantic_score in zip(candidate_indices, semantic_scores):
                japanese_entry = japanese_entries[idx]
                phonetic_score = self._compute_phonetic_score(
                    tamil_entry, japanese_entry, phonetic_method,
                )
                base_score = combine_scores(phonetic_score, semantic_score, self.score_config)
                english_shared_score = min(
                    tamil_english_scores.get(tamil_entry.lexicon.normalized_word, 0.0),
                    japanese_english_scores.get(japanese_entry.lexicon.normalized_word, 0.0),
                )
                kata_ratio = japanese_katakana_ratios.get(japanese_entry.lexicon.normalized_word, 0.0)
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
                gold_label = self._gold_label(tamil_entry.lexicon, japanese_entry.lexicon)
                split = self._pair_split(tamil_entry.lexicon, japanese_entry.lexicon)
                row = {
                    "tamil_word": tamil_entry.lexicon.word,
                    "japanese_word": japanese_entry.lexicon.word,
                    "tamil_gloss": tamil_entry.lexicon.gloss,
                    "japanese_gloss": japanese_entry.lexicon.gloss,
                    "phonetic_score": round(float(phonetic_score), 6),
                    "semantic_score": round(float(semantic_score), 6),
                    "english_shared_score": round(float(english_shared_score), 6),
                    "final_score": round(float(final_score), 6),
                    "gold_label": gold_label,
                    "eval_split": split,
                }
                if len(tamil_heap) < top_n:
                    heapq.heappush(tamil_heap, (final_score, _counter, row))
                elif final_score > tamil_heap[0][0]:
                    heapq.heapreplace(tamil_heap, (final_score, _counter, row))
                _counter += 1

            scored_rows.extend(r for _, _c, r in tamil_heap)

        frame = words_to_dataframe(scored_rows)
        if hasattr(frame, "sort_values"):
            frame = frame.sort_values(by="final_score", ascending=False)
        records = frame_to_records(frame)
        threshold_pairs = [row for row in records if float(row["final_score"]) >= self.score_config.threshold]
        top_pairs = self._top_pairs_by_tamil(records, top_n=top_n)
        eval_split = self._evaluate_split(records, top_n=top_n)
        summary = V2Summary(
            tamil_words=len(tamil_entries),
            japanese_words=len(japanese_entries),
            candidate_pairs=candidate_total,
            scored_pairs=len(records),
            threshold_pairs=len(threshold_pairs),
            top_pairs=top_pairs[:print_top_k],
            eval_split=eval_split,
        )
        return V2Output(results=frame, summary=summary)

    @staticmethod
    def save_results(output: V2Output, output_csv: str | Path) -> None:
        save_dataframe(output.results, output_csv)

    def _prepare_entries(
        self,
        entries: list[LexiconEntry],
        *,
        language: str,
        semantic_backend: str,
    ) -> list[V2WordEntry]:
        prepared: list[V2WordEntry] = []
        for entry in entries:
            phonetic: PhoneticResult = self.transcriber.to_phonetic(entry.normalized_word, language)
            semantic_text = self._semantic_text(entry, phonetic.phonetic, semantic_backend)
            prepared.append(
                V2WordEntry(
                    lexicon=entry,
                    phonetic=phonetic.phonetic,
                    bucket=phonetic.bucket,
                    semantic_text=semantic_text,
                    ipa=phonetic.ipa,
                )
            )
        return prepared

    @staticmethod
    def _semantic_text(entry: LexiconEntry, phonetic: str, backend: str) -> str:
        backend = (backend or "hybrid_subword").lower()
        gloss = entry.gloss.strip().lower()
        if backend == "phonetic_subword":
            return phonetic
        if backend == "gloss_subword":
            return gloss if gloss else phonetic
        if gloss:
            return f"{gloss} {phonetic}"
        return phonetic

    @staticmethod
    def _build_bucket_index(entries: list[V2WordEntry]) -> dict[str, list[int]]:
        index: dict[str, list[int]] = {}
        for i, entry in enumerate(entries):
            index.setdefault(entry.bucket, []).append(i)
        return index

    @staticmethod
    def _build_length_index(entries: list[V2WordEntry]) -> dict[int, list[int]]:
        index: dict[int, list[int]] = {}
        for i, entry in enumerate(entries):
            index.setdefault(len(entry.phonetic), []).append(i)
        return index

    def _candidate_indices(
        self,
        tamil_entry: V2WordEntry,
        japanese_entries: list[V2WordEntry],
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
        if len(japanese_entries) <= 20 or len(candidates) < max(8, len(japanese_entries) // 3):
            candidates.update(range(len(japanese_entries)))
        return sorted(candidates)

    @staticmethod
    def _gold_label(tamil_entry: LexiconEntry, japanese_entry: LexiconEntry) -> int:
        if tamil_entry.concept_id and japanese_entry.concept_id and tamil_entry.concept_id == japanese_entry.concept_id:
            return 1
        return 0

    @staticmethod
    def _pair_split(tamil_entry: LexiconEntry, japanese_entry: LexiconEntry) -> str:
        tamil_status = tamil_entry.loan_status.strip().lower().replace("-", "_")
        japanese_status = japanese_entry.loan_status.strip().lower().replace("-", "_")
        loan_tags = {"loan", "known_loan"}
        non_loan_tags = {"non_loan", "native"}
        if tamil_status in loan_tags and japanese_status in loan_tags:
            return "known_loan"
        if tamil_status in non_loan_tags and japanese_status in non_loan_tags:
            return "non_loan"
        return "unknown"

    @staticmethod
    def _top_pairs_by_tamil(records: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            grouped.setdefault(str(record["tamil_word"]), []).append(record)
        top_rows: list[dict[str, Any]] = []
        for tamil_word in sorted(grouped):
            top_rows.extend(sorted(grouped[tamil_word], key=lambda row: float(row["final_score"]), reverse=True)[:top_n])
        return top_rows

    def _evaluate_split(self, records: list[dict[str, Any]], top_n: int) -> dict[str, float | int]:
        split_counts = {"known_loan": 0, "non_loan": 0, "unknown": 0}
        positive_by_split = {"known_loan": 0, "non_loan": 0, "unknown": 0}
        for row in records:
            split = str(row.get("eval_split", "unknown"))
            split_counts[split] = split_counts.get(split, 0) + 1
            if int(row.get("gold_label", 0)) == 1:
                positive_by_split[split] = positive_by_split.get(split, 0) + 1

        top_rows = self._top_pairs_by_tamil(records, top_n=1)
        top1_hits: dict[str, int] = {"known_loan": 0, "non_loan": 0, "unknown": 0}
        top1_total: dict[str, int] = {"known_loan": 0, "non_loan": 0, "unknown": 0}
        for row in top_rows:
            split = str(row.get("eval_split", "unknown"))
            top1_total[split] = top1_total.get(split, 0) + 1
            if int(row.get("gold_label", 0)) == 1:
                top1_hits[split] = top1_hits.get(split, 0) + 1

        def _rate(split: str) -> float:
            total = top1_total.get(split, 0)
            if total == 0:
                return 0.0
            return round(top1_hits.get(split, 0) / total, 4)

        # ── Precision / Recall / F1 at threshold ──
        threshold = self.score_config.threshold
        tp = sum(1 for r in records if float(r["final_score"]) >= threshold and int(r.get("gold_label", 0)) == 1)
        fp = sum(1 for r in records if float(r["final_score"]) >= threshold and int(r.get("gold_label", 0)) == 0)
        fn = sum(1 for r in records if float(r["final_score"]) < threshold and int(r.get("gold_label", 0)) == 1)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        # ── Mean Reciprocal Rank (MRR) for known loan pairs ──
        grouped_by_tamil: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            grouped_by_tamil.setdefault(str(r["tamil_word"]), []).append(r)
        reciprocal_ranks: list[float] = []
        for tamil_word, group in grouped_by_tamil.items():
            sorted_group = sorted(group, key=lambda row: float(row["final_score"]), reverse=True)
            for rank, row in enumerate(sorted_group, start=1):
                if int(row.get("gold_label", 0)) == 1:
                    reciprocal_ranks.append(1.0 / rank)
                    break
        mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0

        return {
            "known_loan_pairs": split_counts.get("known_loan", 0),
            "non_loan_pairs": split_counts.get("non_loan", 0),
            "unknown_pairs": split_counts.get("unknown", 0),
            "known_loan_positive_pairs": positive_by_split.get("known_loan", 0),
            "non_loan_positive_pairs": positive_by_split.get("non_loan", 0),
            "known_loan_top1_hit_rate": _rate("known_loan"),
            "non_loan_top1_hit_rate": _rate("non_loan"),
            "unknown_top1_hit_rate": _rate("unknown"),
            "precision_at_threshold": round(precision, 4),
            "recall_at_threshold": round(recall, 4),
            "f1_at_threshold": round(f1, 4),
            "mean_reciprocal_rank": round(mrr, 4),
            "evaluated_top_n": top_n,
        }


# ── Module-level helpers (for n-gram pre-filtering) ──────────────────

def _ngram_set_for(text: str, n: int = 2) -> set[str]:
    """Compute n-gram set for a phonetic string."""
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def _ngram_jaccard_precomputed(left_set: set[str], right_set: set[str]) -> float:
    """Jaccard coefficient using pre-computed n-gram sets."""
    if not left_set or not right_set:
        return 0.0
    intersection = len(left_set & right_set)
    union = len(left_set | right_set)
    if union == 0:
        return 0.0
    return intersection / union

