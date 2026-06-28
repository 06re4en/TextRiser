from __future__ import annotations

from app.context_builder import ContextBuilder
from app.models import DocumentResult, DocumentSearchResponse, SearchResult


def _chunk(chunk_id: str, document_id: str, score: float, text: str, chunk_index: int) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        file_path=f"C:/docs/{document_id}.txt",
        file_name=f"{document_id}.txt",
        extension=".txt",
        chunk_index=chunk_index,
        text=text,
        score=score,
    )


def _document(document_id: int, score: float, chunks: list[SearchResult]) -> DocumentResult:
    return DocumentResult(
        document_id=document_id,
        file_path=f"C:/docs/{document_id}.txt",
        file_name=f"{document_id}.txt",
        extension=".txt",
        score=score,
        matched_chunks=chunks,
        best_chunk=chunks[0],
    )


def _response(documents: list[DocumentResult]) -> DocumentSearchResponse:
    return DocumentSearchResponse(query="q", documents=documents, total_documents=len(documents), total_chunks=10, time_ms=1.0)


def test_context_builder_includes_best_chunk_for_each_document(test_logger):
    doc1 = _document(1, 0.95, [_chunk("11", "1", 0.1, "best one", 0), _chunk("12", "1", 0.3, "extra one", 1)])
    doc2 = _document(2, 0.90, [_chunk("21", "2", 0.2, "best two", 0), _chunk("22", "2", 0.4, "extra two", 1)])
    builder = ContextBuilder(test_logger)

    chunks = builder.build(_response([doc1, doc2]), max_context_chunks=10, max_context_chars=10000)

    assert any(item.document_id == 1 and item.is_best_chunk for item in chunks)
    assert any(item.document_id == 2 and item.is_best_chunk for item in chunks)


def test_context_builder_respects_max_context_chunks(test_logger):
    doc = _document(
        1,
        0.95,
        [
            _chunk("11", "1", 0.1, "best one", 0),
            _chunk("12", "1", 0.2, "extra one", 1),
            _chunk("13", "1", 0.3, "extra two", 2),
        ],
    )
    builder = ContextBuilder(test_logger)

    chunks = builder.build(_response([doc]), max_context_chunks=2, max_context_chars=10000)

    assert len(chunks) == 2


def test_context_builder_respects_max_context_chars(test_logger):
    doc = _document(
        1,
        0.95,
        [
            _chunk("11", "1", 0.1, "a" * 40, 0),
            _chunk("12", "1", 0.2, "b" * 40, 1),
            _chunk("13", "1", 0.3, "c" * 40, 2),
        ],
    )
    builder = ContextBuilder(test_logger)

    chunks = builder.build(_response([doc]), max_context_chunks=10, max_context_chars=70)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == 11


def test_context_builder_deduplicates_by_normalized_text(test_logger):
    doc1 = _document(1, 0.95, [_chunk("11", "1", 0.1, "Machine   Learning", 0)])
    doc2 = _document(2, 0.90, [_chunk("21", "2", 0.2, "machine learning", 0)])
    builder = ContextBuilder(test_logger)

    chunks = builder.build(_response([doc1, doc2]), max_context_chunks=10, max_context_chars=10000)

    assert len(chunks) == 1


def test_context_builder_preserves_priority_order(test_logger):
    doc1 = _document(1, 0.95, [_chunk("11", "1", 0.1, "doc1 best", 0), _chunk("12", "1", 0.4, "doc1 extra", 1)])
    doc2 = _document(2, 0.90, [_chunk("21", "2", 0.2, "doc2 best", 0), _chunk("22", "2", 0.5, "doc2 extra", 1)])
    builder = ContextBuilder(test_logger)

    chunks = builder.build(_response([doc1, doc2]), max_context_chunks=10, max_context_chars=10000)

    assert [item.chunk_id for item in chunks] == [11, 12, 21, 22]
