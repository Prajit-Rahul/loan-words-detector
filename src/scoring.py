"""Final score aggregation for Tamil-Japanese loanword candidates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreConfig:
    """Configurable weighting for the two similarity signals."""

    phonetic_weight: float = 0.5
    semantic_weight: float = 0.5
    threshold: float = 0.5
    english_penalty_weight: float = 0.6
    katakana_penalty_weight: float = 0.2
    english_penalty_enabled: bool = True

    def normalized(self) -> "ScoreConfig":
        total = self.phonetic_weight + self.semantic_weight
        if total <= 0:
            raise ValueError("At least one score weight must be positive.")
        return ScoreConfig(
            phonetic_weight=self.phonetic_weight / total,
            semantic_weight=self.semantic_weight / total,
            threshold=self.threshold,
            english_penalty_weight=self.english_penalty_weight,
            katakana_penalty_weight=self.katakana_penalty_weight,
            english_penalty_enabled=self.english_penalty_enabled,
        )


def combine_scores(phonetic_score: float, semantic_score: float, config: ScoreConfig) -> float:
    """Combine the phonetic and embedding scores into a final score."""

    normalized = config.normalized()
    return (phonetic_score * normalized.phonetic_weight) + (semantic_score * normalized.semantic_weight)


def apply_english_penalty(
    base_score: float,
    *,
    english_shared_score: float,
    katakana_ratio: float,
    config: ScoreConfig,
) -> float:
    """Downweight pairs likely explained by shared English origin."""

    if not config.english_penalty_enabled:
        return base_score
    shared = max(0.0, min(1.0, english_shared_score))
    kata = max(0.0, min(1.0, katakana_ratio))
    penalty = (config.english_penalty_weight * shared) + (config.katakana_penalty_weight * shared * kata)
    penalty = max(0.0, min(0.95, penalty))
    return max(0.0, min(1.0, base_score * (1.0 - penalty)))
