"""Needleman-Wunsch global phonetic alignment for loanword detection.

Provides affine-gap alignment with configurable substitution costs,
particularly useful for modeling vowel epenthesis and deletion patterns
common in loanword adaptations (e.g., Japanese epenthetic vowels).
"""

from __future__ import annotations

from typing import Any

try:
    import panphon.distance  # type: ignore

    _panphon_distance = panphon.distance.Distance()
except Exception:  # pragma: no cover - optional dependency.
    _panphon_distance = None  # type: ignore[assignment]


_VOWELS = set("aeiou")


def _default_substitution_cost(left: str, right: str) -> float:
    """Basic substitution cost using vowel/consonant grouping."""
    if left == right:
        return 0.0
    if left in _VOWELS and right in _VOWELS:
        return 0.35
    if (left in _VOWELS) != (right in _VOWELS):
        return 1.0
    return 0.8


def _panphon_substitution_cost(left: str, right: str) -> float:
    """Substitution cost based on panphon articulatory feature distance."""
    if left == right:
        return 0.0
    if _panphon_distance is None:
        return _default_substitution_cost(left, right)
    try:
        # panphon feature edit distance returns a value in [0, 1]
        dist = _panphon_distance.feature_edit_distance(left, right)
        return min(1.0, dist)
    except Exception:
        return _default_substitution_cost(left, right)


def needleman_wunsch_align(
    left: str,
    right: str,
    *,
    gap_open: float = -1.0,
    gap_extend: float = -0.3,
    match_score: float = 1.0,
    use_panphon: bool = True,
) -> tuple[str, str, float]:
    """Needleman-Wunsch global alignment with affine gap penalties.

    Returns the aligned left sequence, aligned right sequence, and raw score.
    Gaps in the alignment are represented by '-'.

    Parameters
    ----------
    left, right : str
        Phonetic strings to align (romanized or IPA).
    gap_open : float
        Penalty for opening a new gap (negative).
    gap_extend : float
        Penalty for extending an existing gap (negative).
    match_score : float
        Reward for a perfect match.
    use_panphon : bool
        If True and panphon is available, use feature-based substitution costs.
    """
    if not left and not right:
        return "", "", 0.0
    if not left:
        return "-" * len(right), right, gap_open + gap_extend * (len(right) - 1)
    if not right:
        return left, "-" * len(left), gap_open + gap_extend * (len(left) - 1)

    sub_cost_fn = _panphon_substitution_cost if use_panphon else _default_substitution_cost

    m, n = len(left), len(right)
    NEG_INF = float("-inf")

    # M[i][j] = best score ending with a match/mismatch at (i, j)
    # X[i][j] = best score ending with a gap in right (deletion from left)
    # Y[i][j] = best score ending with a gap in left (insertion from right)
    M = [[NEG_INF] * (n + 1) for _ in range(m + 1)]
    X = [[NEG_INF] * (n + 1) for _ in range(m + 1)]
    Y = [[NEG_INF] * (n + 1) for _ in range(m + 1)]

    M[0][0] = 0.0
    for i in range(1, m + 1):
        X[i][0] = gap_open + gap_extend * (i - 1)
    for j in range(1, n + 1):
        Y[0][j] = gap_open + gap_extend * (j - 1)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = sub_cost_fn(left[i - 1], right[j - 1])
            s = match_score - cost if cost < 1.0 else -cost
            best_prev = max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1])
            M[i][j] = best_prev + s

            X[i][j] = max(
                M[i - 1][j] + gap_open,
                X[i - 1][j] + gap_extend,
            )

            Y[i][j] = max(
                M[i][j - 1] + gap_open,
                Y[i][j - 1] + gap_extend,
            )

    # Traceback
    aligned_left: list[str] = []
    aligned_right: list[str] = []
    i, j = m, n

    # Determine which matrix has the best final score
    final_scores = {
        "M": M[m][n],
        "X": X[m][n],
        "Y": Y[m][n],
    }
    current = max(final_scores, key=lambda k: final_scores[k])
    best_score = final_scores[current]

    while i > 0 or j > 0:
        if current == "M" and i > 0 and j > 0:
            aligned_left.append(left[i - 1])
            aligned_right.append(right[j - 1])
            prev_scores = {"M": M[i - 1][j - 1], "X": X[i - 1][j - 1], "Y": Y[i - 1][j - 1]}
            current = max(prev_scores, key=lambda k: prev_scores[k])
            i -= 1
            j -= 1
        elif current == "X" and i > 0:
            aligned_left.append(left[i - 1])
            aligned_right.append("-")
            if M[i - 1][j] + gap_open >= X[i - 1][j] + gap_extend:
                current = "M"
            else:
                current = "X"
            i -= 1
        elif j > 0:
            aligned_left.append("-")
            aligned_right.append(right[j - 1])
            if M[i][j - 1] + gap_open >= Y[i][j - 1] + gap_extend:
                current = "M"
            else:
                current = "Y"
            j -= 1
        else:
            break

    aligned_left.reverse()
    aligned_right.reverse()
    return "".join(aligned_left), "".join(aligned_right), best_score


def alignment_similarity(
    left: str,
    right: str,
    *,
    gap_open: float = -1.0,
    gap_extend: float = -0.3,
    match_score: float = 1.0,
    use_panphon: bool = True,
) -> float:
    """Return a [0, 1] similarity score derived from Needleman-Wunsch alignment.

    The raw NW score is normalized against the best possible score (all matches)
    to produce a value in [0, 1].
    """
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0

    _, _, raw_score = needleman_wunsch_align(
        left,
        right,
        gap_open=gap_open,
        gap_extend=gap_extend,
        match_score=match_score,
        use_panphon=use_panphon,
    )

    # Best possible score: all characters match perfectly
    max_possible = match_score * max(len(left), len(right))
    if max_possible <= 0:
        return 0.0

    normalized = raw_score / max_possible
    return max(0.0, min(1.0, normalized))
