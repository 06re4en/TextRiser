"""TXT parser implementation."""

from __future__ import annotations

from pathlib import Path

from app.models import ParseResult
from app.parsers.base import BaseParser


class TxtParser(BaseParser):
    """Parser for plain text files."""

    def parse(self, file_path: Path) -> ParseResult:
        """Read UTF-8 text file and return parse result."""
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            return ParseResult(
                text=text,
                metadata={"file_path": str(file_path)},
                pages_count=None,
                parser_name=self.__class__.__name__,
                status="success",
            )
        except Exception as exc:  # pragma: no cover
            return ParseResult(
                text="",
                metadata={"file_path": str(file_path)},
                pages_count=None,
                parser_name=self.__class__.__name__,
                status="error",
                error_message=str(exc),
            )
