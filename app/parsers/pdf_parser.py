"""PDF parser implementation."""

from __future__ import annotations

from pathlib import Path
import string

from pypdf import PdfReader

from app.models import ParseResult
from app.parsers.base import BaseParser


class PdfParser(BaseParser):
    """Parser for PDF documents using pypdf."""

    @staticmethod
    def _quality_score(text: str) -> float:
        """Estimate extraction quality for selecting best PDF text mode."""
        if not text:
            return 0.0

        non_space_chars = [char for char in text if not char.isspace()]
        if not non_space_chars:
            return 0.0

        allowed_punct = set(string.punctuation + "??????")
        good = 0
        suspicious = 0

        for char in non_space_chars:
            code = ord(char)
            is_cyrillic = 0x0400 <= code <= 0x052F
            is_latin = ("A" <= char <= "Z") or ("a" <= char <= "z")
            is_digit = char.isdigit()
            is_punct = char in allowed_punct

            if is_cyrillic or is_latin or is_digit or is_punct:
                good += 1

            if 0x0250 <= code <= 0x02AF or char == "\uFFFD":
                suspicious += 1

        total = len(non_space_chars)
        good_ratio = good / total
        suspicious_ratio = suspicious / total
        return good_ratio - suspicious_ratio

    def _extract_text_with_mode(self, reader: PdfReader, mode: str | None) -> str:
        """Extract text from all pages with chosen pypdf mode."""
        pages_text: list[str] = []
        for page in reader.pages:
            if mode is None:
                page_text = page.extract_text() or ""
            else:
                page_text = page.extract_text(extraction_mode=mode) or ""
            pages_text.append(page_text)
        return "\n".join(pages_text).strip()

    def parse(self, file_path: Path) -> ParseResult:
        """Extract text from PDF and detect potential garbled output."""
        try:
            reader = PdfReader(str(file_path))
            default_text = self._extract_text_with_mode(reader, None)
            layout_text = self._extract_text_with_mode(reader, "layout")

            default_score = self._quality_score(default_text)
            layout_score = self._quality_score(layout_text)
            text = layout_text if layout_score > default_score else default_text
            quality_score = max(default_score, layout_score)
            is_garbled = 1 if quality_score < 0.25 else 0

            return ParseResult(
                text=text,
                metadata={
                    "file_path": str(file_path),
                    "text_quality_score": round(quality_score, 4),
                    "is_garbled_text": is_garbled,
                },
                pages_count=len(reader.pages),
                parser_name=self.__class__.__name__,
                status="success",
            )
        except Exception as exc:
            return ParseResult(
                text="",
                metadata={"file_path": str(file_path)},
                pages_count=None,
                parser_name=self.__class__.__name__,
                status="error",
                error_message=str(exc),
            )
