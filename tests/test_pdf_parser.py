from __future__ import annotations

from pathlib import Path

from app.parsers.pdf_parser import PdfParser


class _FakePage:
    def __init__(self, text: str):
        self._text = text

    def extract_text(self, extraction_mode=None):
        if extraction_mode == "layout":
            return self._text + " layout"
        return self._text


class _FakeReader:
    def __init__(self, _path: str):
        self.pages = [_FakePage("Hello PDF")]


def test_pdf_parser_extracts_text(monkeypatch):
    monkeypatch.setattr("app.parsers.pdf_parser.PdfReader", _FakeReader)
    result = PdfParser().parse(Path("dummy.pdf"))

    assert result.status == "success"
    assert result.text in {"Hello PDF", "Hello PDF layout"}
    assert result.pages_count == 1
    assert "text_quality_score" in result.metadata
    assert "is_garbled_text" in result.metadata


def test_pdf_parser_handles_broken_pdf(tmp_path: Path):
    file_path = tmp_path / "broken.pdf"
    file_path.write_bytes(b"not a real pdf")

    result = PdfParser().parse(file_path)

    assert result.status == "error"
    assert result.text == ""
    assert result.error_message
