"""Document-level aggregation for chunk-level retrieval results."""

from __future__ import annotations

from collections import defaultdict
import logging
from typing import Callable

from app.db.sqlite_manager import SQLiteManager
from app.models import DocumentResult, SearchResult


ScoreStrategy = Callable[[list[SearchResult]], float]


def chunk_relevance(distance_score: float) -> float:
    """Convert distance-like score to relevance where larger means better."""
    return 1.0 / (1.0 + max(distance_score, 0.0))


def default_document_score(chunk_results: list[SearchResult]) -> float:
    """Calculate document score with dominant top-chunk relevance."""
    if not chunk_results:
        return 0.0

    relevances = sorted((chunk_relevance(item.score) for item in chunk_results), reverse=True)
    best_relevance = relevances[0]
    top_3 = relevances[:3]
    mean_top_3_relevance = sum(top_3) / len(top_3)
    coverage_bonus = min(len(relevances), 3) / 3
    return 0.75 * best_relevance + 0.20 * mean_top_3_relevance + 0.05 * coverage_bonus


class DocumentAggregator:
    """Aggregate semantic chunk hits into ranked document-level results."""

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        logger: logging.Logger,
        score_strategy: ScoreStrategy | None = None,
    ):
        self.sqlite_manager = sqlite_manager
        self.logger = logger
        self.score_strategy = score_strategy or default_document_score

    def aggregate(self, chunk_results: list[SearchResult], top_n_docs: int = 10) -> list[DocumentResult]:
        """Group chunks by document, score documents, and return top results."""
        if top_n_docs <= 0:
            raise ValueError("top_n_docs must be greater than 0")
        if not chunk_results:
            return []

        grouped_results: dict[int, list[SearchResult]] = defaultdict(list)
        for result in chunk_results:
            try:
                document_id = int(result.document_id)
            except (TypeError, ValueError):
                self.logger.warning('Skipping chunk with invalid document_id="%s"', result.document_id)
                continue
            grouped_results[document_id].append(result)

        documents: list[DocumentResult] = []
        for document_id, matched_chunks in grouped_results.items():
            if not matched_chunks:
                continue

            try:
                best_chunk = max(matched_chunks, key=lambda item: chunk_relevance(item.score))
                document_score = self.score_strategy(matched_chunks)
                file_path, file_name, extension = self._resolve_document_metadata(document_id, best_chunk)
                documents.append(
                    DocumentResult(
                        document_id=document_id,
                        file_path=file_path,
                        file_name=file_name,
                        extension=extension,
                        score=document_score,
                        matched_chunks=sorted(
                            matched_chunks,
                            key=lambda item: chunk_relevance(item.score),
                            reverse=True,
                        ),
                        best_chunk=best_chunk,
                    )
                )
            except Exception:
                self.logger.exception("Failed to aggregate document_id=%s", document_id)

        documents.sort(key=lambda item: item.score, reverse=True)
        return documents[:top_n_docs]

    def _resolve_document_metadata(self, document_id: int, best_chunk: SearchResult) -> tuple[str, str, str]:
        try:
            metadata = self.sqlite_manager.get_document_by_id(document_id)
        except Exception:
            self.logger.exception("Failed to read document metadata from SQLite for document_id=%s", document_id)
            metadata = None

        if metadata:
            return (
                str(metadata.get("file_path", best_chunk.file_path)),
                str(metadata.get("file_name", best_chunk.file_name)),
                str(metadata.get("extension", best_chunk.extension)),
            )

        self.logger.warning(
            "Document metadata not found in SQLite for document_id=%s, using chunk metadata fallback",
            document_id,
        )
        return best_chunk.file_path, best_chunk.file_name, best_chunk.extension
