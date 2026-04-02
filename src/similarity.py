"""Similarity helpers for loanword detection.

The module provides a lightweight embedding backend for semantic similarity and a
Levenshtein-based phonetic similarity score.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any, Sequence

try:  # Preferred: rapidfuzz is 10-100x faster than python-Levenshtein.
    from rapidfuzz.distance import Levenshtein as _rf_levenshtein  # type: ignore
    from rapidfuzz.distance import JaroWinkler as _rf_jw  # type: ignore

    def _fast_levenshtein(left: str, right: str) -> int:
        return _rf_levenshtein.distance(left, right)

    def _fast_levenshtein_normalized(left: str, right: str, score_cutoff: float = 0.0) -> float:
        return _rf_levenshtein.normalized_similarity(left, right, score_cutoff=score_cutoff)

    def _fast_jaro_winkler(left: str, right: str, score_cutoff: float = 0.0) -> float:
        return _rf_jw.normalized_similarity(left, right, score_cutoff=score_cutoff)

except Exception:  # pragma: no cover - fallback.
    _rf_levenshtein = None  # type: ignore[assignment]
    _rf_jw = None  # type: ignore[assignment]
    _fast_levenshtein = None  # type: ignore[assignment]
    _fast_levenshtein_normalized = None  # type: ignore[assignment]
    _fast_jaro_winkler = None  # type: ignore[assignment]

try:  # Optional accelerator for semantic embeddings.
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity  # type: ignore
except Exception:  # pragma: no cover - sklearn is optional in this environment.
    TfidfVectorizer = None  # type: ignore[assignment]
    sklearn_cosine_similarity = None  # type: ignore[assignment]

try:  # Optional pretrained embedding backend.
    from gensim.models import KeyedVectors  # type: ignore
except Exception:  # pragma: no cover - gensim is optional in this environment.
    KeyedVectors = None  # type: ignore[assignment]

try:  # Optional: panphon for IPA feature vector distance.
    import panphon.distance  # type: ignore
    _panphon_dist = panphon.distance.Distance()
except Exception:  # pragma: no cover - optional dependency.
    _panphon_dist = None  # type: ignore[assignment]

try:
    from scipy.sparse import vstack as sparse_vstack  # type: ignore
except Exception:  # pragma: no cover
    sparse_vstack = None  # type: ignore[assignment]


def _levenshtein_distance_fallback(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (left_char != right_char)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def levenshtein_similarity(left: str, right: str, *, score_cutoff: float = 0.0) -> float:
    """Return a normalized Levenshtein similarity in the range [0, 1].

    When using rapidfuzz, supports early termination via score_cutoff:
    if the result would be below cutoff, returns 0.0 immediately.
    """

    left = left or ""
    right = right or ""
    if not left and not right:
        return 1.0
    if _fast_levenshtein_normalized is not None:
        return _fast_levenshtein_normalized(left, right, score_cutoff=score_cutoff)
    # Pure-Python fallback
    distance = _levenshtein_distance_fallback(left, right)
    scale = max(len(left), len(right), 1)
    result = max(0.0, 1.0 - (distance / scale))
    if result < score_cutoff:
        return 0.0
    return result


def jaro_winkler_similarity(left: str, right: str, *, score_cutoff: float = 0.0) -> float:
    """Return Jaro-Winkler similarity in [0, 1]. Requires rapidfuzz."""
    left = left or ""
    right = right or ""
    if not left and not right:
        return 1.0
    if _fast_jaro_winkler is not None:
        return _fast_jaro_winkler(left, right, score_cutoff=score_cutoff)
    # Fallback to Levenshtein when Jaro-Winkler unavailable
    return levenshtein_similarity(left, right, score_cutoff=score_cutoff)


_VOWEL_SET = set("aeiou")
_PHONEME_GROUPS = {
    "k": "stop",
    "g": "stop",
    "t": "stop",
    "d": "stop",
    "p": "stop",
    "b": "stop",
    "c": "affricate",
    "j": "affricate",
    "s": "fricative",
    "z": "fricative",
    "f": "fricative",
    "v": "fricative",
    "h": "fricative",
    "m": "nasal",
    "n": "nasal",
    "r": "liquid",
    "l": "liquid",
    "w": "glide",
    "y": "glide",
}


def weighted_phonetic_similarity(left: str, right: str) -> float:
    """Weighted edit similarity with lower costs for same phoneme classes.

    For longer strings, delegates to rapidfuzz (C++/SIMD) for speed.
    For short strings (≤4 chars), uses the linguistically-aware weighted DP.
    """

    left = left or ""
    right = right or ""
    if not left and not right:
        return 1.0
    if left == right:
        return 1.0
    # For longer strings, rapidfuzz is 100-200x faster and the per-char
    # class weighting matters less relative to overall edit structure.
    if _fast_levenshtein_normalized is not None and max(len(left), len(right)) > 4:
        return _fast_levenshtein_normalized(left, right)
    # Short strings: use linguistically-aware weighted edit distance
    distance = _weighted_edit_distance(left, right)
    scale = max(len(left), len(right), 1)
    return max(0.0, 1.0 - (distance / float(scale)))


def _substitution_cost(left_char: str, right_char: str) -> float:
    if left_char == right_char:
        return 0.0
    left_is_vowel = left_char in _VOWEL_SET
    right_is_vowel = right_char in _VOWEL_SET
    if left_is_vowel and right_is_vowel:
        return 0.35
    if left_is_vowel != right_is_vowel:
        return 1.0
    left_group = _PHONEME_GROUPS.get(left_char, "other")
    right_group = _PHONEME_GROUPS.get(right_char, "other")
    if left_group == right_group:
        return 0.5
    return 1.0


def _weighted_edit_distance(left: str, right: str) -> float:
    if left == right:
        return 0.0
    rows = len(left) + 1
    cols = len(right) + 1
    table = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = float(i)
    for j in range(cols):
        table[0][j] = float(j)

    for i in range(1, rows):
        for j in range(1, cols):
            delete = table[i - 1][j] + 1.0
            insert = table[i][j - 1] + 1.0
            substitute = table[i - 1][j - 1] + _substitution_cost(left[i - 1], right[j - 1])
            table[i][j] = min(delete, insert, substitute)
    return table[-1][-1]


def panphon_similarity(left_ipa: str, right_ipa: str) -> float:
    """Compute phonetic similarity using panphon articulatory feature vectors.

    Returns a value in [0, 1] where 1.0 means identical feature vectors.
    Requires IPA transcriptions (not romanized text).
    Falls back to weighted_phonetic_similarity when panphon is unavailable.
    """
    if not left_ipa or not right_ipa:
        return 0.0
    if _panphon_dist is None:
        return weighted_phonetic_similarity(left_ipa, right_ipa)
    try:
        dist = _panphon_dist.weighted_feature_edit_distance(left_ipa, right_ipa)
        max_len = max(len(left_ipa), len(right_ipa), 1)
        return max(0.0, 1.0 - (dist / max_len))
    except Exception:
        return weighted_phonetic_similarity(left_ipa, right_ipa)


# ── N-gram pre-filter utilities ─────────────────────────────────────────

def ngram_set(text: str, n: int = 2) -> set[str]:
    """Return the set of character n-grams for a string."""
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def ngram_jaccard(left: str, right: str, n: int = 2) -> float:
    """Character n-gram Jaccard coefficient for fast pre-filtering.

    Returns a value in [0, 1]. Pairs with very low Jaccard (< 0.1)
    are extremely unlikely to be phonetically similar and can be pruned.
    This is ~100x faster than full edit distance computation.
    """
    left_set = ngram_set(left, n)
    right_set = ngram_set(right, n)
    if not left_set or not right_set:
        return 0.0
    intersection = len(left_set & right_set)
    union = len(left_set | right_set)
    if union == 0:
        return 0.0
    return intersection / union


@dataclass
class EmbeddingConfig:
    """Configuration for the subword embedding backend."""

    min_ngram: int = 2
    max_ngram: int = 4
    max_features: int = 5000


class SubwordEmbeddingModel:
    """Cross-lingual embedding space built from phonetic subword features.

    The model intentionally uses phonetic forms rather than raw scripts so Tamil
    and Japanese words land in the same vector space.
    """

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self._use_sklearn = TfidfVectorizer is not None and sklearn_cosine_similarity is not None
        self._vectorizer: Any = None
        self._feature_index: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._documents: list[str] = []
        self._pretrained_model: Any = None

    def load_pretrained(self, model_path: str | Path) -> bool:
        """Load pretrained vectors through gensim when available.

        Supports `.bin` (word2vec binary) and plain-text `.vec/.txt` formats.
        Returns True on success, False otherwise.
        """

        if KeyedVectors is None:
            return False
        path = Path(model_path)
        if not path.exists():
            return False
        try:
            if path.suffix.lower() == ".bin":
                self._pretrained_model = KeyedVectors.load_word2vec_format(str(path), binary=True)
            else:
                self._pretrained_model = KeyedVectors.load_word2vec_format(str(path), binary=False)
            return True
        except Exception:
            self._pretrained_model = None
            return False

    def fit(self, texts: Sequence[str]) -> "SubwordEmbeddingModel":
        corpus = [self._prepare_text(text) for text in texts]
        self._documents = corpus
        if self._use_sklearn:
            self._vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(self.config.min_ngram, self.config.max_ngram),
                lowercase=False,
                max_features=self.config.max_features,
                norm="l2",
            )
            self._vectorizer.fit(corpus)
            return self

        # Pure Python TF-IDF fallback.
        documents_ngrams = [self._ngrams(doc) for doc in corpus]
        document_frequency: Counter[str] = Counter()
        for grams in documents_ngrams:
            document_frequency.update(set(grams))
        total_documents = max(len(corpus), 1)
        self._feature_index = {}
        self._idf = {}
        for feature in sorted(document_frequency):
            self._feature_index.setdefault(feature, len(self._feature_index))
            self._idf[feature] = 1.0 + (total_documents / (1.0 + document_frequency[feature]))
        return self

    def transform(self, text: str) -> Any:
        prepared = self._prepare_text(text)
        if self._use_sklearn:
            return self._vectorizer.transform([prepared])
        grams = self._ngrams(prepared)
        counts = Counter(grams)
        total = sum(counts.values()) or 1
        vector: dict[str, float] = {}
        for gram, count in counts.items():
            if gram not in self._idf:
                continue
            tf = count / total
            vector[gram] = tf * self._idf[gram]
        return vector

    def transform_many(self, texts: Sequence[str]) -> list[Any]:
        if self._use_sklearn and texts:
            prepared = [self._prepare_text(t) for t in texts]
            return [self._vectorizer.transform([p]) for p in prepared]
        return [self.transform(text) for text in texts]

    def transform_batch_matrix(self, texts: Sequence[str]) -> Any:
        """Transform a list of texts into a single CSR sparse matrix (one row per text).

        This is much faster than calling transform() per text, as sklearn
        processes all texts in one vectorizer.transform() call.
        Returns None if no texts provided.
        """
        if not texts:
            return None
        if self._use_sklearn:
            prepared = [self._prepare_text(t) for t in texts]
            return self._vectorizer.transform(prepared)  # single CSR matrix
        # dict fallback: return list of dicts
        return [self.transform(t) for t in texts]

    def batch_cosine_similarity_indexed(self, left_text: str, right_matrix: Any, indices: list[int]) -> list[float]:
        """Compute cosine similarity between left_text and selected rows of right_matrix.

        right_matrix: CSR sparse matrix (from transform_batch_matrix) or list of dicts
        indices: row indices to compare against
        """
        if not indices:
            return []
        left_vector = self.transform(left_text)
        if self._use_sklearn and right_matrix is not None and not isinstance(right_matrix, list):
            # Index selected rows from the pre-computed matrix
            candidate_matrix = right_matrix[indices]
            scores = sklearn_cosine_similarity(left_vector, candidate_matrix)
            return [float(v) for v in scores.ravel().tolist()]
        # dict fallback
        if isinstance(right_matrix, list):
            return [_cosine_similarity_dict(left_vector, right_matrix[i]) for i in indices]
        return [0.0] * len(indices)

    def cosine_similarity(self, left_text: str, right_text: str) -> float:
        left_vector = self.transform(left_text)
        right_vector = self.transform(right_text)
        if self._use_sklearn:
            score = sklearn_cosine_similarity(left_vector, right_vector)[0, 0]
            return float(score)
        return _cosine_similarity_dict(left_vector, right_vector)

    def cosine_similarity_with_vectors(self, left_vector: Any, right_vector: Any) -> float:
        if self._use_sklearn:
            score = sklearn_cosine_similarity(left_vector, right_vector)[0, 0]
            return float(score)
        return _cosine_similarity_dict(left_vector, right_vector)

    def batch_cosine_similarity(self, left_text: str, right_texts: Sequence[str]) -> list[float]:
        if self._pretrained_model is not None:
            return [self._pretrained_similarity(left_text, right_text) for right_text in right_texts]
        if not right_texts:
            return []
        left_vector = self.transform(left_text)
        right_vectors = self.transform_many(right_texts)
        if self._use_sklearn:
            # Stack individual sparse rows into a proper 2D sparse matrix
            if sparse_vstack is not None:
                right_matrix = sparse_vstack(right_vectors)
            else:
                import scipy.sparse
                right_matrix = scipy.sparse.vstack(right_vectors)
            scores = sklearn_cosine_similarity(left_vector, right_matrix)
            return [float(value) for value in scores.ravel().tolist()]
        return [_cosine_similarity_dict(left_vector, vector) for vector in right_vectors]

    def _pretrained_similarity(self, left_text: str, right_text: str) -> float:
        if self._pretrained_model is None:
            return 0.0
        if left_text in self._pretrained_model and right_text in self._pretrained_model:
            left_vector = self._pretrained_model[left_text]
            right_vector = self._pretrained_model[right_text]
            denominator = (float((left_vector**2).sum()) ** 0.5) * (float((right_vector**2).sum()) ** 0.5)
            if denominator == 0.0:
                return 0.0
            return float((left_vector @ right_vector) / denominator)
        return 0.0

    def _prepare_text(self, text: str) -> str:
        return text.strip().lower()

    def _ngrams(self, text: str) -> list[str]:
        padded = f"<{text}>"
        ngrams: list[str] = []
        for size in range(self.config.min_ngram, self.config.max_ngram + 1):
            if size > len(padded):
                continue
            for index in range(len(padded) - size + 1):
                ngrams.append(padded[index : index + size])
        return ngrams


def _cosine_similarity_dict(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    shared_keys = left.keys() & right.keys()
    dot_product = sum(left[key] * right[key] for key in shared_keys)
    if dot_product == 0.0:
        return 0.0
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product / (left_norm * right_norm)


class SemanticScorer:
    """Switchable semantic backend used by v2 pipeline."""

    def __init__(self, backend: str = "phonetic_subword", pretrained_embeddings: str | Path | None = None) -> None:
        self.backend = backend
        self.model = SubwordEmbeddingModel()
        self.pretrained_embeddings = pretrained_embeddings
        self._fitted = False

    def fit(self, corpus: Sequence[str]) -> None:
        self.model.fit(corpus)
        if self.pretrained_embeddings is not None:
            self.model.load_pretrained(self.pretrained_embeddings)
        self._fitted = True

    def batch_similarity(self, left_text: str, right_texts: Sequence[str]) -> list[float]:
        if not self._fitted:
            raise RuntimeError("SemanticScorer.fit must be called before scoring.")
        return self.model.batch_cosine_similarity(left_text, right_texts)

    def batch_similarity_with_matrix(
        self,
        left_text: str,
        right_matrix: Any,
        indices: list[int],
    ) -> list[float]:
        """Compute semantic similarity using a pre-computed matrix.

        right_matrix: output of model.transform_batch_matrix(all_japanese_texts)
        indices: candidate row indices into right_matrix
        """
        if not self._fitted:
            raise RuntimeError("SemanticScorer.fit must be called before scoring.")
        return self.model.batch_cosine_similarity_indexed(left_text, right_matrix, indices)
