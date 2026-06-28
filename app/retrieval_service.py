"""Retrieval service orchestrating semantic search over indexed chunks."""

from __future__ import annotations

import logging
import re
from time import perf_counter
from typing import Any

from app.embeddings.embedding_service import EmbeddingService
from app.models import SearchResponse, SearchResult
from app.vector_store.chroma_manager import ChromaManager

_MULTISPACE_RE = re.compile(r"\s+")


class RetrievalService:
    """Coordinates query normalization, embedding, and vector search."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        chroma_manager: ChromaManager,
        logger: logging.Logger,
        max_top_k: int = 100,
    ):
        self.embedding_service = embedding_service
        self.chroma_manager = chroma_manager
        self.logger = logger
        self.max_top_k = max_top_k

    @staticmethod
    def normalize_query(query: str) -> str:
        """Normalize user query by trimming and collapsing whitespace."""
        return _MULTISPACE_RE.sub(" ", query.strip())

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return semantic search results for query."""
        return self.search_with_response(query=query, top_k=top_k).results

    def search_with_response(self, query: str, top_k: int = 5) -> SearchResponse:
        """Return typed search response with metadata and normalized query."""
        total_started = perf_counter()
        self.logger.info('Search started | query="%s" top_k=%s', query, top_k)
        try:
            normalized_top_k = self._normalize_top_k(top_k)
            normalized_query = self._validate_and_normalize_query(query)

            if not normalized_query:
                elapsed = perf_counter() - total_started
                self.logger.warning("Empty search query received")
                self.logger.info("Search finished in %.3fs | results=0", elapsed)
                return SearchResponse(query="", top_k=normalized_top_k, results=[])

            query_variants = self._build_query_variants(normalized_query)
            embedding_started = perf_counter()
            embeddings = [self.embedding_service.embed_query(variant) for variant in query_variants]
            self.logger.info(
                "Query embedding computed in %.3fs | variants=%d",
                perf_counter() - embedding_started,
                len(query_variants),
            )

            vector_started = perf_counter()
            raw_results_batches = [
                self.chroma_manager.search(query_embedding=embedding, top_k=normalized_top_k) for embedding in embeddings
            ]
            self.logger.info("Vector search completed in %.3fs", perf_counter() - vector_started)

            results = self._merge_result_batches(raw_results_batches, normalized_top_k)
            if not results:
                self.logger.warning('No results found for query="%s"', normalized_query)

            elapsed = perf_counter() - total_started
            self.logger.info("Search finished in %.3fs | results=%d", elapsed, len(results))
            return SearchResponse(query=normalized_query, top_k=normalized_top_k, results=results)
        except Exception:
            self.logger.exception("Search failed")
            raise

    def _normalize_top_k(self, top_k: int) -> int:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if top_k > self.max_top_k:
            self.logger.warning(
                "top_k=%s is too large; clamped to max_top_k=%s",
                top_k,
                self.max_top_k,
            )
            return self.max_top_k
        return top_k

    def _validate_and_normalize_query(self, query: str) -> str:
        started = perf_counter()
        if query is None:
            self.logger.warning("Empty search query received")
            return ""
        normalized = self.normalize_query(query)
        self.logger.info("Query normalized in %.3fs", perf_counter() - started)
        return normalized

    @staticmethod
    def _first_row(items: Any) -> list[Any]:
        if not isinstance(items, list) or not items:
            return []
        if isinstance(items[0], list):
            return items[0]
        return items

    def _build_results(self, raw_results: dict[str, Any]) -> list[SearchResult]:
        ids = self._first_row(raw_results.get("ids", []))
        metadatas = self._first_row(raw_results.get("metadatas", []))
        distances = self._first_row(raw_results.get("distances", []))
        documents = self._first_row(raw_results.get("documents", []))

        size = min(len(ids), len(metadatas), len(distances), len(documents))
        results: list[SearchResult] = []
        for index in range(size):
            metadata = metadatas[index] or {}
            chunk_id = str(metadata.get("chunk_id", ids[index]))
            document_id = str(metadata.get("document_id", ""))
            result = SearchResult(
                chunk_id=chunk_id,
                document_id=document_id,
                file_path=str(metadata.get("file_path", "")),
                file_name=str(metadata.get("file_name", "")),
                extension=str(metadata.get("extension", "")),
                chunk_index=int(metadata.get("chunk_index", 0)),
                text=str(documents[index] or ""),
                score=float(distances[index]),
            )
            results.append(result)

        return results

    def _merge_result_batches(self, raw_results_batches: list[dict[str, Any]], top_k: int) -> list[SearchResult]:
        best_by_chunk_id: dict[str, SearchResult] = {}
        for raw_results in raw_results_batches:
            for result in self._build_results(raw_results):
                existing = best_by_chunk_id.get(result.chunk_id)
                if existing is None or result.score < existing.score:
                    best_by_chunk_id[result.chunk_id] = result

        merged = sorted(best_by_chunk_id.values(), key=lambda item: item.score)
        return merged[:top_k]

    def _build_query_variants(self, normalized_query: str) -> list[str]:
        return [normalized_query]
