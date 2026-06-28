"""Service for document-level search over chunk retrieval results."""

from __future__ import annotations

import logging
import re
from time import perf_counter

from app.document_aggregator import DocumentAggregator
from app.models import DocumentSearchResponse
from app.retrieval_service import RetrievalService

_MULTISPACE_RE = re.compile(r"\s+")


class DocumentSearchService:
    """Orchestrates chunk retrieval and document-level aggregation."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        aggregator: DocumentAggregator,
        logger: logging.Logger,
        max_top_k_chunks: int = 100,
    ):
        self.retrieval_service = retrieval_service
        self.aggregator = aggregator
        self.logger = logger
        self.max_top_k_chunks = max_top_k_chunks

    def search(self, query: str, top_k_chunks: int = 50, top_n_docs: int = 10) -> DocumentSearchResponse:
        """Search relevant documents by query."""
        started = perf_counter()
        self.logger.info('Document search started | query="%s" top_k_chunks=%s top_n_docs=%s', query, top_k_chunks, top_n_docs)

        normalized_query = self._normalize_query(query)
        self.logger.info('Query normalized | normalized_query="%s"', normalized_query)

        normalized_top_k_chunks = self._normalize_top_k_chunks(top_k_chunks)
        self._validate_top_n_docs(top_n_docs)

        self.logger.info("Chunk retrieval started")
        chunk_results = self.retrieval_service.search(query=normalized_query, top_k=normalized_top_k_chunks)
        self.logger.info("Chunk retrieval finished | chunks=%s", len(chunk_results))

        self.logger.info("Aggregation started")
        documents = self.aggregator.aggregate(chunk_results=chunk_results, top_n_docs=top_n_docs)
        self.logger.info("Aggregation finished | documents=%s", len(documents))
        if documents:
            self.logger.info('Top document | file="%s" score=%.4f', documents[0].file_name, documents[0].score)

        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.info("Document search finished in %.2f ms", elapsed_ms)
        return DocumentSearchResponse(
            query=normalized_query,
            documents=documents,
            total_documents=len(documents),
            total_chunks=len(chunk_results),
            time_ms=elapsed_ms,
        )

    def _normalize_query(self, query: str) -> str:
        if query is None:
            raise ValueError("query must not be empty")
        normalized = _MULTISPACE_RE.sub(" ", query.strip())
        if not normalized:
            raise ValueError("query must not be empty")
        return normalized

    def _normalize_top_k_chunks(self, top_k_chunks: int) -> int:
        if top_k_chunks <= 0:
            raise ValueError("top_k_chunks must be greater than 0")
        if top_k_chunks > self.max_top_k_chunks:
            self.logger.warning(
                "top_k_chunks=%s is too large; clamped to max_top_k_chunks=%s",
                top_k_chunks,
                self.max_top_k_chunks,
            )
            return self.max_top_k_chunks
        return top_k_chunks

    @staticmethod
    def _validate_top_n_docs(top_n_docs: int) -> None:
        if top_n_docs <= 0:
            raise ValueError("top_n_docs must be greater than 0")
