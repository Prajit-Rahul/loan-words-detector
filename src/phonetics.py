"""Language-specific phonetic conversion utilities.

The implementation prefers optional third-party backends when they are available,
but also includes deterministic fallbacks so the prototype runs in a minimal
Python environment without external services.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

try:  # Optional: if installed, epitran can provide richer transliteration.
    import epitran  # type: ignore
except Exception:  # pragma: no cover - optional dependency.
    epitran = None  # type: ignore[assignment]

try:  # Optional backend support; rarely available in this workspace.
    from phonemizer import phonemize  # type: ignore
except Exception:  # pragma: no cover - optional dependency.
    phonemize = None  # type: ignore[assignment]

try:  # Optional: panphon for IPA feature vector distance.
    import panphon  # type: ignore
    import panphon.distance  # type: ignore
    _panphon_ft = panphon.FeatureTable()
except Exception:  # pragma: no cover - optional dependency.
    panphon = None  # type: ignore[assignment]
    _panphon_ft = None  # type: ignore[assignment]


_VOWELS = set("aeiou")
_NON_LETTER_RE = re.compile(r"[^a-z]+")


_TAMIL_INDEPENDENT_VOWELS = {
    "அ": "a",
    "ஆ": "aa",
    "இ": "i",
    "ஈ": "ii",
    "உ": "u",
    "ஊ": "uu",
    "எ": "e",
    "ஏ": "ee",
    "ஐ": "ai",
    "ஒ": "o",
    "ஓ": "oo",
    "ஔ": "au",
}

_TAMIL_DEPENDENT_VOWELS = {
    "ா": "aa",
    "ி": "i",
    "ீ": "ii",
    "ு": "u",
    "ூ": "uu",
    "ெ": "e",
    "ே": "ee",
    "ை": "ai",
    "ொ": "o",
    "ோ": "oo",
    "ௌ": "au",
    "்": "",
}

_TAMIL_CONSONANTS = {
    "க": "k",
    "ங": "ng",
    "ச": "c",
    "ஜ": "j",
    "ஞ": "ny",
    "ட": "tt",   # retroflex stop (distinct from dental)
    "ண": "nn",   # retroflex nasal
    "த": "t",    # dental stop
    "ந": "n",    # dental nasal
    "ப": "p",
    "ம": "m",
    "ய": "y",
    "ர": "r",
    "ல": "l",
    "வ": "v",
    "ழ": "zh",   # retroflex approximant
    "ள": "ll",   # retroflex lateral
    "ற": "rr",   # alveolar trill
    "ன": "n",
    "ஷ": "sh",
    "ஸ": "s",
    "ஹ": "h",
    "ஶ": "sh",
    "ஃ": "h",
}

_TAMIL_FOREIGN_CLUSTERS = {
    "க்ஷ": "ksh",
    "ஸ்ரீ": "shri",
}

_HIRAGANA_BASE = {
    "あ": "a",
    "い": "i",
    "う": "u",
    "え": "e",
    "お": "o",
    "か": "ka",
    "き": "ki",
    "く": "ku",
    "け": "ke",
    "こ": "ko",
    "さ": "sa",
    "し": "shi",
    "す": "su",
    "せ": "se",
    "そ": "so",
    "た": "ta",
    "ち": "chi",
    "つ": "tsu",
    "て": "te",
    "と": "to",
    "な": "na",
    "に": "ni",
    "ぬ": "nu",
    "ね": "ne",
    "の": "no",
    "は": "ha",
    "ひ": "hi",
    "ふ": "fu",
    "へ": "he",
    "ほ": "ho",
    "ま": "ma",
    "み": "mi",
    "む": "mu",
    "め": "me",
    "も": "mo",
    "や": "ya",
    "ゆ": "yu",
    "よ": "yo",
    "ら": "ra",
    "り": "ri",
    "る": "ru",
    "れ": "re",
    "ろ": "ro",
    "わ": "wa",
    "を": "o",
    "ん": "n",
    "が": "ga",
    "ぎ": "gi",
    "ぐ": "gu",
    "げ": "ge",
    "ご": "go",
    "ざ": "za",
    "じ": "ji",
    "ず": "zu",
    "ぜ": "ze",
    "ぞ": "zo",
    "だ": "da",
    "ぢ": "ji",
    "づ": "zu",
    "で": "de",
    "ど": "do",
    "ば": "ba",
    "び": "bi",
    "ぶ": "bu",
    "べ": "be",
    "ぼ": "bo",
    "ぱ": "pa",
    "ぴ": "pi",
    "ぷ": "pu",
    "ぺ": "pe",
    "ぽ": "po",
    "ゔ": "vu",
    "ぁ": "a",
    "ぃ": "i",
    "ぅ": "u",
    "ぇ": "e",
    "ぉ": "o",
    "ゎ": "wa",
}

_JAPANESE_DIGRAPHS = {
    "きゃ": "kya",
    "きゅ": "kyu",
    "きょ": "kyo",
    "ぎゃ": "gya",
    "ぎゅ": "gyu",
    "ぎょ": "gyo",
    "しゃ": "sha",
    "しゅ": "shu",
    "しょ": "sho",
    "じゃ": "ja",
    "じゅ": "ju",
    "じょ": "jo",
    "ちゃ": "cha",
    "ちゅ": "chu",
    "ちょ": "cho",
    "にゃ": "nya",
    "にゅ": "nyu",
    "にょ": "nyo",
    "ひゃ": "hya",
    "ひゅ": "hyu",
    "ひょ": "hyo",
    "びゃ": "bya",
    "びゅ": "byu",
    "びょ": "byo",
    "ぴゃ": "pya",
    "ぴゅ": "pyu",
    "ぴょ": "pyo",
    "みゃ": "mya",
    "みゅ": "myu",
    "みょ": "myo",
    "りゃ": "rya",
    "りゅ": "ryu",
    "りょ": "ryo",
    "てぃ": "ti",
    "でぃ": "di",
    "とぅ": "tu",
    "どぅ": "du",
    "ふぁ": "fa",
    "ふぃ": "fi",
    "ふぇ": "fe",
    "ふぉ": "fo",
    "ふゅ": "fyu",
    "うぃ": "wi",
    "うぇ": "we",
    "うぉ": "wo",
    "しぇ": "she",
    "じぇ": "je",
    "ちぇ": "che",
    "つぁ": "tsa",
    "つぃ": "tsi",
    "つぇ": "tse",
    "つぉ": "tso",
    "くぁ": "kwa",
    "くぃ": "kwi",
    "くぇ": "kwe",
    "くぉ": "kwo",
    "ぐぁ": "gwa",
    "ぐぃ": "gwi",
    "ぐぇ": "gwe",
    "ぐぉ": "gwo",
    "ゔぁ": "va",
    "ゔぃ": "vi",
    "ゔぇ": "ve",
    "ゔぉ": "vo",
    "ゔゅ": "vyu",
    "ぁ": "a",
    "ぃ": "i",
    "ぅ": "u",
    "ぇ": "e",
    "ぉ": "o",
    "ゎ": "wa",
}

_SMALL_TSU = {"っ", "ッ"}
_LONG_VOWEL_MARK = "ー"


# ── ASJP sound-class mapping ─────────────────────────────────────────────
# Maps romanized phonemes to ASJP classes, used by the Automated Similarity
# Judgment Program for cross-linguistic comparison. This gives linguistically
# meaningful pruning buckets rather than ad-hoc consonant skeletons.
_ASJP_MAP: dict[str, str] = {
    # Stops
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "g",
    # Affricates
    "c": "c", "j": "j", "ch": "c", "ts": "c", "dz": "j",
    # Fricatives
    "f": "f", "v": "v", "s": "s", "z": "z", "sh": "S", "zh": "Z",
    "h": "h", "x": "x",
    # Nasals
    "m": "m", "n": "n", "ng": "N", "ny": "N", "nn": "n",
    # Liquids / Glides
    "r": "r", "rr": "r", "l": "l", "ll": "l", "w": "w", "y": "y",
    # Retroflex (mapped to nearest ASJP class)
    "tt": "t",
    # Vowels
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
    "aa": "a", "ee": "e", "ii": "i", "oo": "o", "uu": "u",
    "ai": "a", "au": "a",
}


@dataclass
class PhoneticResult:
    """Canonical phonetic representation and its coarse bucket."""

    phonetic: str
    bucket: str
    ipa: str = ""  # IPA representation when available


def _clean_phonetic_text(text: str) -> str:
    lowered = unicodedata.normalize("NFKC", text).lower()
    return _NON_LETTER_RE.sub("", lowered)


def _to_asjp(phonetic: str) -> str:
    """Convert a romanized phonetic string to ASJP sound classes."""
    result: list[str] = []
    i = 0
    lower = phonetic.lower()
    while i < len(lower):
        # Try two-character sequences first
        if i + 1 < len(lower):
            digraph = lower[i:i + 2]
            if digraph in _ASJP_MAP:
                result.append(_ASJP_MAP[digraph])
                i += 2
                continue
        char = lower[i]
        if char in _ASJP_MAP:
            result.append(_ASJP_MAP[char])
        i += 1
    return "".join(result)


def _normalize_bucket(phonetic: str) -> str:
    """Generate a pruning bucket key using ASJP sound classes.

    ASJP classes group sounds by cross-linguistic similarity, producing
    much better candidate buckets than the previous consonant skeleton.
    """
    asjp = _to_asjp(phonetic)
    if not asjp:
        return ""
    # Keep only consonant classes for the bucket (drop vowels)
    asjp_vowels = set("aeiou")
    consonants = "".join(c for c in asjp if c not in asjp_vowels)
    if not consonants:
        consonants = asjp
    return consonants[:6]


def _repeat_last_vowel(text: str) -> str:
    for char in reversed(text):
        if char in _VOWELS:
            return char
    return ""


def _geminate(syllable: str) -> str:
    if not syllable:
        return syllable
    if syllable[0] in _VOWELS:
        return syllable
    return syllable[0] + syllable


def _katakana_to_hiragana(text: str) -> str:
    converted: list[str] = []
    for char in text:
        codepoint = ord(char)
        if 0x30A1 <= codepoint <= 0x30F6:
            converted.append(chr(codepoint - 0x60))
        else:
            converted.append(char)
    return "".join(converted)


def romanize_tamil(text: str) -> str:
    """Romanize Tamil text into a compact Latin representation."""

    normalized = unicodedata.normalize("NFKC", text)
    result: list[str] = []
    i = 0
    while i < len(normalized):
        matched = False
        for cluster, translit in _TAMIL_FOREIGN_CLUSTERS.items():
            if normalized.startswith(cluster, i):
                result.append(translit)
                i += len(cluster)
                matched = True
                break
        if matched:
            continue

        char = normalized[i]
        if char in _TAMIL_INDEPENDENT_VOWELS:
            result.append(_TAMIL_INDEPENDENT_VOWELS[char])
            i += 1
            continue
        if char in _TAMIL_CONSONANTS:
            base = _TAMIL_CONSONANTS[char]
            next_index = i + 1
            if next_index < len(normalized) and normalized[next_index] in _TAMIL_DEPENDENT_VOWELS:
                vowel = _TAMIL_DEPENDENT_VOWELS[normalized[next_index]]
                result.append(f"{base}{vowel}")
                i += 2
            else:
                result.append(f"{base}a")
                i += 1
            continue
        if char in _TAMIL_DEPENDENT_VOWELS:
            result.append(_TAMIL_DEPENDENT_VOWELS[char])
            i += 1
            continue
        i += 1
    return _clean_phonetic_text("".join(result))


def romanize_japanese(text: str) -> str:
    """Romanize Japanese kana into a Hepburn-like Latin representation."""

    normalized = _katakana_to_hiragana(unicodedata.normalize("NFKC", text))
    result: list[str] = []
    i = 0
    geminate_next = False

    while i < len(normalized):
        char = normalized[i]

        if char in _SMALL_TSU:
            geminate_next = True
            i += 1
            continue

        if char == _LONG_VOWEL_MARK:
            if result:
                result.append(_repeat_last_vowel(result[-1]))
            i += 1
            continue

        two_char = normalized[i : i + 2]
        syllable = _JAPANESE_DIGRAPHS.get(two_char)
        if syllable is not None:
            i += 2
        else:
            syllable = _HIRAGANA_BASE.get(char)
            if syllable is None:
                # Keep unknown characters out of the phonetic form rather than
                # failing the pipeline on less common kanji or symbols.
                i += 1
                continue
            i += 1

        if geminate_next:
            syllable = _geminate(syllable)
            geminate_next = False

        result.append(syllable)

    return _clean_phonetic_text("".join(result))


class PhoneticTranscriber:
    """Script-aware transliteration with optional third-party backends."""

    def __init__(self) -> None:
        self._epitran_tamil = self._build_epitran("tam-Taml")
        self._epitran_japanese = self._build_epitran("jpn-Hrkt")

    @staticmethod
    def _build_epitran(code: str) -> Any:
        if epitran is None:
            return None
        try:
            return epitran.Epitran(code)
        except Exception:
            return None

    def to_phonetic(self, text: str, language: str) -> PhoneticResult:
        language = language.lower()
        if language.startswith("ta"):
            phonetic = self._transliterate_tamil(text)
        elif language.startswith("ja"):
            phonetic = self._transliterate_japanese(text)
        else:
            phonetic = _clean_phonetic_text(text)
        ipa = self._to_ipa(text, language)
        return PhoneticResult(phonetic=phonetic, bucket=_normalize_bucket(phonetic), ipa=ipa)

    def _to_ipa(self, text: str, language: str) -> str:
        """Attempt to produce an IPA transcription using epitran."""
        language = language.lower()
        epi = None
        if language.startswith("ta"):
            epi = self._epitran_tamil
        elif language.startswith("ja"):
            epi = self._epitran_japanese
        if epi is not None:
            try:
                return epi.transliterate(text)
            except Exception:
                pass
        return ""

    def _transliterate_tamil(self, text: str) -> str:
        if self._epitran_tamil is not None:
            try:
                transliterated = self._epitran_tamil.transliterate(text)
                cleaned = _clean_phonetic_text(transliterated)
                if cleaned:
                    return cleaned
            except Exception:
                pass
        if phonemize is not None:
            try:
                transliterated = phonemize(text, language="ta", backend="espeak", strip=True, preserve_punctuation=False)
                cleaned = _clean_phonetic_text(transliterated)
                if cleaned:
                    return cleaned
            except Exception:
                pass
        return romanize_tamil(text)

    def _transliterate_japanese(self, text: str) -> str:
        if self._epitran_japanese is not None:
            try:
                transliterated = self._epitran_japanese.transliterate(text)
                cleaned = _clean_phonetic_text(transliterated)
                if cleaned:
                    return cleaned
            except Exception:
                pass
        return romanize_japanese(text)

    @staticmethod
    def normalize_phonetic(phonetic: str) -> str:
        return _clean_phonetic_text(phonetic)

    @staticmethod
    def bucket_from_phonetic(phonetic: str) -> str:
        return _normalize_bucket(phonetic)

    @staticmethod
    def to_asjp(phonetic: str) -> str:
        """Convert romanized phonetic text to ASJP sound classes."""
        return _to_asjp(phonetic)


@lru_cache(maxsize=4096)
def cached_phonetic(text: str, language: str) -> PhoneticResult:
    """Cache phonetic conversion for repeated lookups."""

    return PhoneticTranscriber().to_phonetic(text, language)
