from __future__ import annotations

from app.document_search_service import DocumentSearchService
from app.models import DocumentResult, SearchResult


class StubRetrievalService:
    def __init__(self, results: list[SearchResult]):
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results


class StubAggregator:
    def __init__(self, documents: list[DocumentResult]):
        self.documents = documents
        self.calls: list[tuple[list[SearchResult], int]] = []

    def aggregate(self, chunk_results: list[SearchResult], top_n_docs: int = 10) -> list[DocumentResult]:
        self.calls.append((chunk_results, top_n_docs))
        return self.documents


def _chunk(chunk_id: str, document_id: str, score: float) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        file_path="C:/tmp/a.txt",
        file_name="a.txt",
        extension=".txt",
        chunk_index=0,
        text="demo",
        score=score,
    )


def _document(document_id: int, score: float) -> DocumentResult:
    best = _chunk(chunk_id=f"{document_id}-best", document_id=str(document_id), score=score)
    return DocumentResult(
        document_id=document_id,
        file_path=f"C:/tmp/{document_id}.txt",
        file_name=f"{document_id}.txt",
        extension=".txt",
        score=score,
        matched_chunks=[best],
        best_chunk=best,
    )


def test_document_search_service_success_flow(test_logger):
    chunks = [_chunk("a1", "1", 0.7), _chunk("a2", "2", 0.8)]
    docs = [_document(2, 0.9), _document(1, 0.8)]
    retrieval = StubRetrievalService(results=chunks)
    aggregator = StubAggregator(documents=docs)
    service = DocumentSearchService(retrieval_service=retrieval, aggregator=aggregator, logger=test_logger)

    response = service.search("  python sqlite  ", top_k_chunks=30, top_n_docs=5)

    assert response.query == "python sqlite"
    assert response.documents == docs
    assert response.total_documents == 2
    assert response.total_chunks == 2
    assert response.time_ms >= 0
    assert retrieval.calls == [("python sqlite", 30)]
    assert aggregator.calls == [(chunks, 5)]


def test_document_search_service_empty_query_raises(test_logger):
    service = DocumentSearchService(
        retrieval_service=StubRetrievalService(results=[]),
        aggregator=StubAggregator(documents=[]),
        logger=test_logger,
    )
    try:
        service.search("   ", top_k_chunks=10, top_n_docs=5)
    except ValueError as exc:
        assert "query" in str(exc)
    else:
        raise AssertionError("ValueError expected for empty query")


def test_document_search_service_invalid_top_k_chunks_raises(test_logger):
    service = DocumentSearchService(
        retrieval_service=StubRetrievalService(results=[]),
        aggregator=StubAggregator(documents=[]),
        logger=test_logger,
    )
    try:
        service.search("python", top_k_chunks=0, top_n_docs=5)
    except ValueError as exc:
        assert "top_k_chunks" in str(exc)
    else:
        raise AssertionError("ValueError expected for invalid top_k_chunks")


def test_document_search_service_invalid_top_n_docs_raises(test_logger):
    service = DocumentSearchService(
        retrieval_service=StubRetrievalService(results=[]),
        aggregator=StubAggregator(documents=[]),
        logger=test_logger,
    )
    try:
        service.search("python", top_k_chunks=10, top_n_docs=0)
    except ValueError as exc:
        assert "top_n_docs" in str(exc)
    else:
        raise AssertionError("ValueError expected for invalid top_n_docs")


def test_document_search_service_empty_retrieval_result_returns_empty_response(test_logger):
    retrieval = StubRetrievalService(results=[])
    aggregator = StubAggregator(documents=[])
    service = DocumentSearchService(retrieval_service=retrieval, aggregator=aggregator, logger=test_logger)

    response = service.search("python", top_k_chunks=50, top_n_docs=10)

    assert response.documents == []
    assert response.total_documents == 0
    assert response.total_chunks == 0
    assert response.time_ms >= 0
