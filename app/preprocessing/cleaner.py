"""Text cleaning module."""

from __future__ import annotations

import re


class TextCleaner:
    """Responsible for normalizing extracted text."""

    _control_chars_re = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
    _spaces_re = re.compile(r"[ \t]{2,}")
    _newlines_re = re.compile(r"\n{3,}")

    def clean(self, text: str) -> str:
        """Normalize whitespace and remove control symbols."""
        if not text:
            return ""

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = self._control_chars_re.sub("", normalized)
        normalized = self._spaces_re.sub(" ", normalized)
        normalized = re.sub(r"\n[ \t]+", "\n", normalized)
        normalized = self._newlines_re.sub("\n\n", normalized)
        return normalized.strip()
