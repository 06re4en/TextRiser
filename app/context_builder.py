"""Builds grounded context chunks from document-level retrieval output."""

from __future__ import annotations

import logging
import re
import zlib

from app.document_aggregator import chunk_relevance
from app.models import ContextChunk, DocumentResult, DocumentSearchResponse, SearchResult

_MULTISPACE_RE = re.compile(r"\s+")


class ContextBuilder:
    """Select and deduplicate chunks for prompt context."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def build(
        self,
        search_response: DocumentSearchResponse,
        max_context_chunks: int,
        max_context_chars: int,
    ) -> list[ContextChunk]:
        """Build context chunks from already-ranked document search response."""
        if max_context_chunks <= 0:
            raise ValueError("max_context_chunks must be greater than 0")
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than 0")

        documents = search_response.documents
        self.logger.info("Context build started | input_documents=%s", len(documents))

        candidates: list[ContextChunk] = []
        for document in documents:
            candidates.append(self._to_context_chunk(document=document, chunk=document.best_chunk, is_best_chunk=True))
            ordered_chunks = sorted(document.matched_chunks, key=lambda item: chunk_relevance(item.score), reverse=True)
            for chunk in ordered_chunks:
                if chunk.chunk_id == document.best_chunk.chunk_id:
                    continue
                candidates.append(self._to_context_chunk(document=document, chunk=chunk, is_best_chunk=False))

        selected, deduplicated_count, truncated_by_chunks, truncated_by_chars = self._deduplicate_chunks(
            candidates=candidates,
            max_context_chunks=max_context_chunks,
            max_context_chars=max_context_chars,
        )

        self.logger.info("Context chunks selected | selected_chunks=%s", len(selected))
        self.logger.info("Context chunks deduplicated | removed_duplicates=%s", deduplicated_count)
        if truncated_by_chunks or truncated_by_chars:
            self.logger.info(
                "Context truncated | by_chunks=%s by_chars=%s max_chunks=%s max_chars=%s",
                truncated_by_chunks,
                truncated_by_chars,
                max_context_chunks,
                max_context_chars,
            )
        self.logger.info("Context build finished")
        return selected

    def _deduplicate_chunks(
        self,
        candidates: list[ContextChunk],
        max_context_chunks: int,
        max_context_chars: int,
    ) -> tuple[list[ContextChunk], int, bool, bool]:
        selected: list[ContextChunk] = []
        deduplicated_count = 0
        total_chars = 0
        seen_normalized_texts: set[str] = set()
        seen_chunk_keys: set[tuple[int, int]] = set()
        truncated_by_chunks = False
        truncated_by_chars = False

        for chunk in candidates:
            chunk_key = (chunk.document_id, chunk.chunk_id)
            if chunk_key in seen_chunk_keys:
                deduplicated_count += 1
                continue

            normalized_text = self._normalize_text(chunk.text)
            if normalized_text in seen_normalized_texts:
                deduplicated_count += 1
                continue

            if len(selected) >= max_context_chunks:
                truncated_by_chunks = True
                break

            chunk_len = len(chunk.text)
            if total_chars + chunk_len > max_context_chars:
                truncated_by_chars = True
                continue

            selected.append(chunk)
            total_chars += chunk_len
            seen_chunk_keys.add(chunk_key)
            seen_normalized_texts.add(normalized_text)

        return selected, deduplicated_count, truncated_by_chunks, truncated_by_chars

    @staticmethod
    def _normalize_text(text: str) -> str:
        return _MULTISPACE_RE.sub(" ", text.strip()).lower()

    def _to_context_chunk(self, document: DocumentResult, chunk: SearchResult, is_best_chunk: bool) -> ContextChunk:
        try:
            chunk_id = int(chunk.chunk_id)
        except (TypeError, ValueError):
            chunk_id = zlib.crc32(str(chunk.chunk_id).encode("utf-8")) & 0x7FFFFFFF

        return ContextChunk(
            document_id=document.document_id,
            chunk_id=chunk_id,
            file_path=document.file_path or chunk.file_path,
            file_name=document.file_name or chunk.file_name,
            extension=document.extension or chunk.extension,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            relevance_score=chunk_relevance(chunk.score),
            is_best_chunk=is_best_chunk,
        )
