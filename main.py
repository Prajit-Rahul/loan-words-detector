"""Command-line entry point for the Tamil-Japanese loanword detector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import LoanwordDetectionPipeline
from src.pipeline_v2 import LoanwordDetectionPipelineV2
from src.scoring import ScoreConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect Tamil-Japanese loanword candidates.")
    parser.add_argument("--mode", choices=["v1", "v2"], default="v2", help="Pipeline mode. Default is v2 with stricter non-English discovery.")
    parser.add_argument("--tamil-csv", required=True, help="Path to the Tamil word CSV file.")
    parser.add_argument("--japanese-csv", required=True, help="Path to the Japanese word CSV file.")
    parser.add_argument("--output-csv", required=True, help="Where to write the scored results CSV.")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top pairs per Tamil word to keep for the summary.")
    parser.add_argument("--print-top-k", type=int, default=20, help="How many top rows to print to the console.")
    parser.add_argument("--threshold", type=float, default=0.55, help="Final-score threshold for filtered evaluation.")
    parser.add_argument("--phonetic-weight", type=float, default=0.6, help="Weight for phonetic similarity.")
    parser.add_argument("--semantic-weight", type=float, default=0.4, help="Weight for embedding similarity.")
    parser.add_argument(
        "--english-csv",
        default=None,
        help="Optional English lexicon CSV (column 'word') used to penalize shared English borrowings.",
    )
    parser.add_argument(
        "--english-penalty-weight",
        type=float,
        default=0.75,
        help="Penalty weight for English-likeness shared by both words.",
    )
    parser.add_argument(
        "--katakana-penalty-weight",
        type=float,
        default=0.2,
        help="Extra penalty weight when Japanese form is katakana-heavy and English-like.",
    )
    parser.add_argument(
        "--disable-english-penalty",
        action="store_true",
        help="Disable the English-origin penalty layer.",
    )
    parser.add_argument(
        "--exclude-english-loans",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hard-filter pairs that are both English-like and katakana-heavy (default: on).",
    )
    parser.add_argument(
        "--english-shared-cutoff",
        type=float,
        default=0.28,
        help="Hard-filter cutoff for shared English-likeness.",
    )
    parser.add_argument(
        "--katakana-cutoff",
        type=float,
        default=0.4,
        help="Hard-filter cutoff for Japanese katakana ratio.",
    )
    parser.add_argument(
        "--exclude-katakana-words",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop katakana-heavy Japanese words before scoring (default: off).",
    )
    parser.add_argument(
        "--remove-english-loan-words",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove English-like source words from both lexicons before scoring in v2 (default: on).",
    )
    parser.add_argument(
        "--english-word-cutoff",
        type=float,
        default=0.38,
        help="English-likeness cutoff for pre-removing words from both lexicons in v2.",
    )
    parser.add_argument(
        "--pretrained-embeddings",
        default=None,
        help="Optional path to pretrained word2vec/fastText vectors (.vec/.txt/.bin) loaded via gensim.",
    )
    parser.add_argument(
        "--semantic-backend",
        choices=["phonetic_subword", "gloss_subword", "hybrid_subword"],
        default="hybrid_subword",
        help="Semantic backend for v2 mode.",
    )
    parser.add_argument(
        "--phonetic-method",
        choices=["weighted", "panphon", "alignment"],
        default="weighted",
        help="Phonetic similarity method: weighted (default), panphon (IPA feature vectors), or alignment (Needleman-Wunsch).",
    )
    parser.add_argument(
        "--ngram-cutoff",
        type=float,
        default=0.05,
        help="N-gram Jaccard pre-filter cutoff. Candidates below this are pruned before scoring. Set to 0 to disable.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers for scoring. 0 = auto-detect CPU count. Default: 1 (single process).",
    )
    return parser.parse_args()


def _records_from_frame(frame: Any) -> list[dict[str, Any]]:
    if hasattr(frame, "to_dict") and frame.__class__.__module__.startswith("pandas"):
        return list(frame.to_dict(orient="records"))
    if hasattr(frame, "to_dicts"):
        return list(frame.to_dicts())
    if isinstance(frame, list):
        return [dict(row) for row in frame]
    raise TypeError("Unsupported result frame type.")


def _print_table(rows: list[dict[str, Any]], limit: int) -> None:
    if not rows:
        print("No candidate pairs were scored.")
        return
    columns = ["tamil_word", "japanese_word", "phonetic_score", "semantic_score", "final_score"]
    if rows and "english_shared_score" in rows[0]:
        columns = ["tamil_word", "japanese_word", "phonetic_score", "semantic_score", "english_shared_score", "final_score"]
    if rows and "gold_label" in rows[0]:
        columns = ["tamil_word", "japanese_word", "phonetic_score", "semantic_score", "english_shared_score", "final_score", "gold_label", "eval_split"]
    widths = {column: len(column) for column in columns}
    preview = rows[:limit]
    for row in preview:
        for column in columns:
            widths[column] = max(widths[column], len(str(row.get(column, ""))))

    header = " | ".join(column.ljust(widths[column]) for column in columns)
    separator = "-+-".join("-" * widths[column] for column in columns)
    print(header)
    print(separator)
    for row in preview:
        print(" | ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns))


def main() -> int:
    args = parse_args()
    config = ScoreConfig(
        phonetic_weight=args.phonetic_weight,
        semantic_weight=args.semantic_weight,
        threshold=args.threshold,
        english_penalty_weight=args.english_penalty_weight,
        katakana_penalty_weight=args.katakana_penalty_weight,
        english_penalty_enabled=not args.disable_english_penalty,
    )
    if args.mode == "v2":
        pipeline_v2 = LoanwordDetectionPipelineV2(score_config=config)
        output = pipeline_v2.run(
            args.tamil_csv,
            args.japanese_csv,
            top_n=args.top_n,
            print_top_k=args.print_top_k,
            semantic_backend=args.semantic_backend,
            pretrained_embeddings=args.pretrained_embeddings,
            english_csv=args.english_csv,
            exclude_english_loans=args.exclude_english_loans,
            english_shared_cutoff=args.english_shared_cutoff,
            katakana_cutoff=args.katakana_cutoff,
            exclude_katakana_words=args.exclude_katakana_words,
            remove_english_loan_words=args.remove_english_loan_words,
            english_word_cutoff=args.english_word_cutoff,
            phonetic_method=args.phonetic_method,
            ngram_cutoff=args.ngram_cutoff,
            workers=args.workers,
        )
        pipeline_v2.save_results(output, args.output_csv)
    else:
        pipeline = LoanwordDetectionPipeline(score_config=config)
        output = pipeline.run(
            args.tamil_csv,
            args.japanese_csv,
            top_n=args.top_n,
            print_top_k=args.print_top_k,
            pretrained_embeddings=args.pretrained_embeddings,
            english_csv=args.english_csv,
            exclude_english_loans=args.exclude_english_loans,
            english_shared_cutoff=args.english_shared_cutoff,
            katakana_cutoff=args.katakana_cutoff,
            exclude_katakana_words=args.exclude_katakana_words,
        )
        pipeline.save_results(output, args.output_csv)

    records = _records_from_frame(output.results)
    print(f"Loaded {output.summary.tamil_words} Tamil words and {output.summary.japanese_words} Japanese words.")
    print(f"Scored {output.summary.scored_pairs} pairs across {output.summary.candidate_pairs} candidates.")
    print(f"Pairs above threshold ({config.threshold:.2f}): {output.summary.threshold_pairs}")
    print()
    print(f"Top {min(args.print_top_k, len(records))} pairs overall:")
    _print_table(records, args.print_top_k)

    if output.summary.top_pairs:
        print()
        print(f"Top {min(args.top_n, len(output.summary.top_pairs))} pairs per Tamil word:")
        _print_table(output.summary.top_pairs, args.print_top_k)

    if args.mode == "v2" and getattr(output.summary, "eval_split", None):
        print()
        print("V2 Evaluation Split:")
        for key, value in output.summary.eval_split.items():
            print(f"- {key}: {value}")

    print()
    print(f"Results written to: {Path(args.output_csv).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
