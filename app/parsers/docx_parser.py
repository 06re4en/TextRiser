"""DOCX parser implementation."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from app.models import ParseResult
from app.parsers.base import BaseParser


class DocxParser(BaseParser):
    """Parser for DOCX files."""

    def parse(self, file_path: Path) -> ParseResult:
        """Extract paragraph text from DOCX."""
        try:
            document = Document(str(file_path))
            lines = [paragraph.text for paragraph in document.paragraphs]
            text = "\n".join(lines).strip()
            return ParseResult(
                text=text,
                metadata={"file_path": str(file_path)},
                pages_count=None,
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
