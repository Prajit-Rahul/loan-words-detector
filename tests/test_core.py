"""Unit tests for the Tamil-Japanese loanword detection engine.

Tests cover phonetics, similarity, alignment, scoring, and pre-filtering.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Phonetics tests ──────────────────────────────────────────────────────

class TestTamilRomanization:
    def test_basic_word(self):
        from src.phonetics import romanize_tamil
        result = romanize_tamil("தமிழ்")
        assert isinstance(result, str)
        assert len(result) > 0
        # "தமிழ்" should produce something like "tamizh" or "tamil"
        assert "t" in result.lower()

    def test_vowel_word(self):
        from src.phonetics import romanize_tamil
        result = romanize_tamil("அம்மா")
        assert isinstance(result, str)
        assert result.startswith("a")

    def test_retroflex_distinction(self):
        from src.phonetics import romanize_tamil
        dental = romanize_tamil("தா")  # dental
        retroflex = romanize_tamil("டா")  # retroflex
        # These should produce different romanizations now
        assert dental != retroflex

    def test_empty_string(self):
        from src.phonetics import romanize_tamil
        result = romanize_tamil("")
        assert result == ""


class TestJapaneseRomanization:
    def test_hiragana(self):
        from src.phonetics import romanize_japanese
        result = romanize_japanese("さくら")
        assert result == "sakura"

    def test_katakana(self):
        from src.phonetics import romanize_japanese
        result = romanize_japanese("カメラ")
        assert result == "kamera"

    def test_digraphs(self):
        from src.phonetics import romanize_japanese
        result = romanize_japanese("しゃ")
        assert result == "sha"

    def test_gemination(self):
        from src.phonetics import romanize_japanese
        result = romanize_japanese("きって")
        assert "tt" in result

    def test_long_vowel(self):
        from src.phonetics import romanize_japanese
        result = romanize_japanese("コーヒー")
        assert "koohii" == result or "ko" in result

    def test_empty_string(self):
        from src.phonetics import romanize_japanese
        result = romanize_japanese("")
        assert result == ""


class TestASJPBucketing:
    def test_asjp_conversion(self):
        from src.phonetics import _to_asjp
        result = _to_asjp("sakura")
        assert "s" in result
        assert "k" in result
        assert "r" in result

    def test_asjp_sound_class_grouping(self):
        from src.phonetics import _to_asjp
        # sh should map to S in ASJP
        result_sh = _to_asjp("sha")
        assert "S" in result_sh

    def test_bucket_generation(self):
        from src.phonetics import _normalize_bucket
        bucket = _normalize_bucket("sakura")
        assert isinstance(bucket, str)
        assert len(bucket) <= 6

    def test_empty_bucket(self):
        from src.phonetics import _normalize_bucket
        assert _normalize_bucket("") == ""


class TestPhoneticTranscriber:
    def test_to_phonetic_tamil(self):
        from src.phonetics import PhoneticTranscriber
        t = PhoneticTranscriber()
        result = t.to_phonetic("நன்றி", "ta")
        assert result.phonetic
        assert result.bucket

    def test_to_phonetic_japanese(self):
        from src.phonetics import PhoneticTranscriber
        t = PhoneticTranscriber()
        result = t.to_phonetic("ありがとう", "ja")
        assert result.phonetic
        assert result.bucket

    def test_has_ipa_field(self):
        from src.phonetics import PhoneticTranscriber
        t = PhoneticTranscriber()
        result = t.to_phonetic("test", "en")
        assert hasattr(result, "ipa")

    def test_to_asjp_method(self):
        from src.phonetics import PhoneticTranscriber
        result = PhoneticTranscriber.to_asjp("kana")
        assert isinstance(result, str)


# ── Similarity tests ─────────────────────────────────────────────────────

class TestLevenshteinSimilarity:
    def test_identical_strings(self):
        from src.similarity import levenshtein_similarity
        assert levenshtein_similarity("hello", "hello") == 1.0

    def test_empty_strings(self):
        from src.similarity import levenshtein_similarity
        assert levenshtein_similarity("", "") == 1.0

    def test_completely_different(self):
        from src.similarity import levenshtein_similarity
        result = levenshtein_similarity("abc", "xyz")
        assert 0.0 <= result <= 1.0
        assert result < 0.5

    def test_similar_strings(self):
        from src.similarity import levenshtein_similarity
        result = levenshtein_similarity("kamera", "camera")
        assert result > 0.7

    def test_score_cutoff(self):
        from src.similarity import levenshtein_similarity
        # With a high cutoff, dissimilar strings should return 0.0
        result = levenshtein_similarity("abc", "xyz", score_cutoff=0.9)
        assert result == 0.0


class TestJaroWinklerSimilarity:
    def test_identical(self):
        from src.similarity import jaro_winkler_similarity
        assert jaro_winkler_similarity("hello", "hello") == 1.0

    def test_similar(self):
        from src.similarity import jaro_winkler_similarity
        result = jaro_winkler_similarity("kamera", "camera")
        assert result > 0.7


class TestWeightedPhoneticSimilarity:
    def test_identical(self):
        from src.similarity import weighted_phonetic_similarity
        assert weighted_phonetic_similarity("sakura", "sakura") == 1.0

    def test_same_class_consonants(self):
        from src.similarity import weighted_phonetic_similarity
        # k and g are both stops — should have lower substitution cost
        kg = weighted_phonetic_similarity("ka", "ga")
        kz = weighted_phonetic_similarity("ka", "za")
        assert kg > kz  # same phoneme class should score higher

    def test_vowel_substitution(self):
        from src.similarity import weighted_phonetic_similarity
        result = weighted_phonetic_similarity("kama", "kuma")
        assert result > 0.8  # vowel swap should be mild penalty


class TestNgramPrefilter:
    def test_ngram_set(self):
        from src.similarity import ngram_set
        result = ngram_set("abcd", n=2)
        assert result == {"ab", "bc", "cd"}

    def test_ngram_set_short(self):
        from src.similarity import ngram_set
        result = ngram_set("a", n=2)
        assert result == {"a"}

    def test_ngram_set_empty(self):
        from src.similarity import ngram_set
        result = ngram_set("", n=2)
        assert result == set()

    def test_ngram_jaccard_identical(self):
        from src.similarity import ngram_jaccard
        assert ngram_jaccard("sakura", "sakura") == 1.0

    def test_ngram_jaccard_different(self):
        from src.similarity import ngram_jaccard
        result = ngram_jaccard("abcde", "vwxyz")
        assert result == 0.0

    def test_ngram_jaccard_partial(self):
        from src.similarity import ngram_jaccard
        result = ngram_jaccard("kamera", "camera")
        assert 0.0 < result < 1.0


# ── Alignment tests ──────────────────────────────────────────────────────

class TestNeedlemanWunschAlignment:
    def test_identical(self):
        from src.alignment import needleman_wunsch_align
        left, right, score = needleman_wunsch_align("abc", "abc", use_panphon=False)
        assert left == "abc"
        assert right == "abc"
        assert score > 0

    def test_with_gap(self):
        from src.alignment import needleman_wunsch_align
        left, right, score = needleman_wunsch_align("abc", "ac", use_panphon=False)
        assert "-" in left or "-" in right
        assert len(left) == len(right)

    def test_empty_strings(self):
        from src.alignment import needleman_wunsch_align
        left, right, score = needleman_wunsch_align("", "", use_panphon=False)
        assert score == 0.0

    def test_one_empty(self):
        from src.alignment import needleman_wunsch_align
        left, right, score = needleman_wunsch_align("abc", "", use_panphon=False)
        assert "-" in right
        assert score < 0  # all gaps

    def test_alignment_similarity_range(self):
        from src.alignment import alignment_similarity
        result = alignment_similarity("sakura", "sakara", use_panphon=False)
        assert 0.0 <= result <= 1.0
        assert result > 0.5

    def test_alignment_similarity_identical(self):
        from src.alignment import alignment_similarity
        result = alignment_similarity("test", "test", use_panphon=False)
        assert result == 1.0


# ── Scoring tests ─────────────────────────────────────────────────────────

class TestScoring:
    def test_combine_scores(self):
        from src.scoring import ScoreConfig, combine_scores
        config = ScoreConfig(phonetic_weight=0.6, semantic_weight=0.4)
        score = combine_scores(1.0, 0.5, config)
        assert abs(score - 0.8) < 0.01

    def test_english_penalty(self):
        from src.scoring import ScoreConfig, apply_english_penalty
        config = ScoreConfig(english_penalty_enabled=True, english_penalty_weight=0.6, katakana_penalty_weight=0.2)
        penalized = apply_english_penalty(
            1.0,
            english_shared_score=0.8,
            katakana_ratio=0.9,
            config=config,
        )
        assert penalized < 1.0

    def test_english_penalty_disabled(self):
        from src.scoring import ScoreConfig, apply_english_penalty
        config = ScoreConfig(english_penalty_enabled=False)
        result = apply_english_penalty(
            0.8,
            english_shared_score=1.0,
            katakana_ratio=1.0,
            config=config,
        )
        assert result == 0.8


# ── Integration test ─────────────────────────────────────────────────────

class TestPipelineIntegration:
    """Smoke test for v2 pipeline on small curated data."""

    def test_curated_run(self):
        from src.pipeline_v2 import LoanwordDetectionPipelineV2
        from src.scoring import ScoreConfig

        data_dir = PROJECT_ROOT / "data"
        tamil_csv = data_dir / "tamil_words_v2.csv"
        japanese_csv = data_dir / "japanese_words_v2.csv"
        english_csv = data_dir / "english_words.csv"

        if not tamil_csv.exists() or not japanese_csv.exists():
            return  # skip if data not available

        config = ScoreConfig(phonetic_weight=0.6, semantic_weight=0.4, threshold=0.5)
        pipeline = LoanwordDetectionPipelineV2(score_config=config)
        output = pipeline.run(
            tamil_csv,
            japanese_csv,
            english_csv=english_csv if english_csv.exists() else None,
            top_n=5,
            print_top_k=5,
            phonetic_method="weighted",
            ngram_cutoff=0.05,
            workers=1,
        )
        assert output.summary.tamil_words > 0
        assert output.summary.japanese_words > 0
        assert output.summary.scored_pairs >= 0

        # Check that new evaluation metrics are present
        eval_split = output.summary.eval_split
        assert "precision_at_threshold" in eval_split
        assert "recall_at_threshold" in eval_split
        assert "f1_at_threshold" in eval_split
        assert "mean_reciprocal_rank" in eval_split
