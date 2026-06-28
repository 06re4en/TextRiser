from __future__ import annotations

from app.preprocessing.chunker import TextChunker


def test_chunker_splits_by_size():
    chunker = TextChunker(chunk_size=5, chunk_overlap=0)
    chunks = chunker.chunk_text("abcdefghij")

    assert len(chunks) == 2
    assert chunks[0].text == "abcde"
    assert chunks[1].text == "fghij"


def test_chunker_overlap():
    chunker = TextChunker(chunk_size=6, chunk_overlap=2)
    chunks = chunker.chunk_text("abcdefghij")

    assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]
    assert chunks[1].char_start == 4


def test_chunker_short_text():
    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk_text("short")

    assert len(chunks) == 1
    assert chunks[0].text == "short"
