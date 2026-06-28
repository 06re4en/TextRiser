"""Content-level hard/soft filtering for noise-heavy text files."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from math import log2
from pathlib import Path
import re
import string

_STOP_WORDS = {
    "и",
    "в",
    "на",
    "по",
    "для",
    "что",
    "как",
    "это",
    "the",
    "and",
    "for",
    "with",
    "from",
    "this",
    "that",
    "is",
    "are",
}
_LOG_LEVEL_RE = re.compile(r"\b(INFO|DEBUG|WARN|WARNING|ERROR|TRACE|FATAL)\b", re.IGNORECASE)
_TS_RE = re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}(:\d{2})?\b")
_PATH_TOKEN_RE = re.compile(
    r"([a-zA-Z]:\\|/usr/|/var/|/home/|\.\./|\.\\/|\\|/|"
    r"\.(cpp|c|h|hpp|obj|dll|exe|o|so|a|json|yaml|yml|toml|ini|cmake)\b|"
    r"\b(-I|-L|-D|/Fo|/OUT:|cmake|ninja|g\+\+|clang|cl\.exe|link\.exe)\b)"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_MULTISPACE_RE = re.compile(r"[ \t]{2,}")
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")


@dataclass(slots=True)
class ContentFilterResult:
    """Filtering decision with diagnostic details."""

    should_skip: bool
    skip_reason: str | None
    include_reason: str | None
    noise_score: int
    metrics: dict[str, float]


class ContentFilter:
    """Apply hard and soft text filters with weighted noise scoring."""

    def __init__(
        self,
        include_file_names: tuple[str, ...],
        include_file_globs: tuple[str, ...],
        min_text_length_for_index: int,
        min_alpha_ratio: float,
        max_line_length: int,
        max_long_line_ratio: float,
        max_log_line_ratio: float,
        max_path_token_ratio: float,
        max_repeated_line_ratio: float,
        min_natural_language_ratio: float,
        max_entropy_score: float,
        noise_score_threshold: int,
        min_non_empty_chars_hard: int,
        max_non_printable_ratio: float,
        max_replacement_char_ratio: float,
    ):
        self._include_file_names = {name.lower() for name in include_file_names}
        self._include_file_globs = tuple(pattern.lower() for pattern in include_file_globs)
        self._min_text_length_for_index = min_text_length_for_index
        self._min_alpha_ratio = min_alpha_ratio
        self._max_line_length = max_line_length
        self._max_long_line_ratio = max_long_line_ratio
        self._max_log_line_ratio = max_log_line_ratio
        self._max_path_token_ratio = max_path_token_ratio
        self._max_repeated_line_ratio = max_repeated_line_ratio
        self._min_natural_language_ratio = min_natural_language_ratio
        self._max_entropy_score = max_entropy_score
        self._noise_score_threshold = noise_score_threshold
        self._min_non_empty_chars_hard = min_non_empty_chars_hard
        self._max_non_printable_ratio = max_non_printable_ratio
        self._max_replacement_char_ratio = max_replacement_char_ratio

    def evaluate(self, file_path: Path, text: str) -> ContentFilterResult:
        """Return skip decision and metrics for parsed text."""
        include_reason = self._match_include(file_path.name)
        raw_metrics = self._raw_garbled_metrics(text)
        if raw_metrics["non_printable_ratio"] > self._max_non_printable_ratio:
            return ContentFilterResult(True, "garbled_text", include_reason, 0, raw_metrics)
        if raw_metrics["replacement_char_ratio"] > self._max_replacement_char_ratio:
            return ContentFilterResult(True, "garbled_text", include_reason, 0, raw_metrics)

        normalized = self._normalize_for_metrics(text)
        meaningful_chars = len([ch for ch in normalized if not ch.isspace()])
        if meaningful_chars == 0:
            return ContentFilterResult(True, "empty_text", include_reason, 0, {"meaningful_chars": 0.0})
        if meaningful_chars < self._min_non_empty_chars_hard:
            return ContentFilterResult(
                True,
                "empty_text",
                include_reason,
                0,
                {"meaningful_chars": float(meaningful_chars)},
            )

        metrics = self._compute_metrics(normalized)
        metrics["meaningful_chars"] = float(meaningful_chars)
        noise_score = 0
        if meaningful_chars < self._min_text_length_for_index:
            noise_score += 1
        if metrics["alpha_ratio"] < self._min_alpha_ratio:
            noise_score += 1
        if metrics["long_line_ratio"] > self._max_long_line_ratio:
            noise_score += 1
        if metrics["log_line_ratio"] > self._max_log_line_ratio:
            noise_score += 2
        if metrics["path_token_ratio"] > self._max_path_token_ratio:
            noise_score += 2
        if metrics["repeated_line_ratio"] > self._max_repeated_line_ratio:
            noise_score += 1
        if metrics["natural_language_ratio"] < self._min_natural_language_ratio:
            noise_score += 1
        if metrics["entropy_score"] > self._max_entropy_score:
            noise_score += 1
        if metrics["structural_non_document"] > 0.0:
            noise_score += 1

        if include_reason and noise_score < self._noise_score_threshold + 2:
            return ContentFilterResult(False, None, include_reason, noise_score, metrics)
        if noise_score >= self._noise_score_threshold:
            return ContentFilterResult(True, "noise_text", include_reason, noise_score, metrics)
        return ContentFilterResult(False, None, include_reason, noise_score, metrics)

    @staticmethod
    def _raw_garbled_metrics(text: str) -> dict[str, float]:
        total_chars = max(len(text), 1)
        printable_count = sum(1 for ch in text if ch in string.printable or ch.isalpha() or ch.isspace())
        non_printable_ratio = max(total_chars - printable_count, 0) / total_chars
        replacement_char_ratio = text.count("\uFFFD") / total_chars
        return {
            "non_printable_ratio": non_printable_ratio,
            "replacement_char_ratio": replacement_char_ratio,
        }

    def _match_include(self, file_name: str) -> str | None:
        normalized = file_name.lower()
        if normalized in self._include_file_names:
            return "explicit_include_name"
        if any(fnmatch(normalized, pattern) for pattern in self._include_file_globs):
            return "explicit_include_glob"
        return None

    @staticmethod
    def _normalize_for_metrics(text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = normalized.replace("\x00", "")
        normalized = _CONTROL_RE.sub("", normalized)
        normalized = _MULTISPACE_RE.sub(" ", normalized)
        return normalized

    def _compute_metrics(self, text: str) -> dict[str, float]:
        lines = text.split("\n")
        non_empty_lines = [line for line in lines if line.strip()]
        printable_count = sum(1 for ch in text if ch in string.printable or ch.isalpha())
        total_chars = max(len(text), 1)
        letters = sum(1 for ch in text if ch.isalpha())
        alpha_ratio = letters / total_chars
        non_printable_ratio = max(total_chars - printable_count, 0) / total_chars
        replacement_char_ratio = text.count("\uFFFD") / total_chars

        max_line_length = max((len(line) for line in lines), default=0)
        long_line_count = sum(1 for line in non_empty_lines if len(line) > self._max_line_length)
        long_line_ratio = long_line_count / max(len(non_empty_lines), 1)
        log_line_ratio = self._log_line_ratio(non_empty_lines)
        path_token_ratio = self._path_token_ratio(text)
        repeated_line_ratio = self._repeated_line_ratio(non_empty_lines)
        natural_language_ratio = self._natural_language_ratio(non_empty_lines)
        entropy_score = self._entropy(text)
        structural_non_document = 1.0 if self._is_structural_non_document(non_empty_lines, long_line_ratio) else 0.0

        return {
            "alpha_ratio": alpha_ratio,
            "max_line_length": float(max_line_length),
            "long_line_ratio": long_line_ratio,
            "log_line_ratio": log_line_ratio,
            "path_token_ratio": path_token_ratio,
            "repeated_line_ratio": repeated_line_ratio,
            "natural_language_ratio": natural_language_ratio,
            "entropy_score": entropy_score,
            "non_printable_ratio": non_printable_ratio,
            "replacement_char_ratio": replacement_char_ratio,
            "structural_non_document": structural_non_document,
        }

    @staticmethod
    def _entropy(text: str) -> float:
        if not text:
            return 0.0
        counts: dict[str, int] = {}
        for char in text:
            counts[char] = counts.get(char, 0) + 1
        total = len(text)
        return -sum((count / total) * log2(count / total) for count in counts.values())

    @staticmethod
    def _repeated_line_ratio(lines: list[str]) -> float:
        if not lines:
            return 0.0
        normalized = [line.strip() for line in lines]
        unique = len(set(normalized))
        return max(len(normalized) - unique, 0) / len(normalized)

    @staticmethod
    def _log_line_ratio(lines: list[str]) -> float:
        if not lines:
            return 0.0
        hits = 0
        for line in lines:
            if _LOG_LEVEL_RE.search(line) or _TS_RE.search(line):
                hits += 1
        return hits / len(lines)

    @staticmethod
    def _path_token_ratio(text: str) -> float:
        tokens = re.findall(r"\S+", text)
        if not tokens:
            return 0.0
        hits = sum(1 for token in tokens if _PATH_TOKEN_RE.search(token))
        return hits / len(tokens)

    @staticmethod
    def _natural_language_ratio(lines: list[str]) -> float:
        if not lines:
            return 0.0
        natural = 0
        for line in lines:
            words = _WORD_RE.findall(line.lower())
            if len(words) < 3:
                continue
            if any(word in _STOP_WORDS for word in words):
                natural += 1
        return natural / len(lines)

    @staticmethod
    def _is_structural_non_document(lines: list[str], long_line_ratio: float) -> bool:
        if not lines:
            return True
        paragraph_like = sum(1 for line in lines if len(line.split()) >= 6)
        if paragraph_like == 0 and long_line_ratio > 0.2:
            return True
        if paragraph_like / len(lines) < 0.1 and len(lines) > 30:
            return True
        return False
