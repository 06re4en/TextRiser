"""Metadata and filename search service."""

from __future__ import annotations

import logging
from time import perf_counter

from app.db.sqlite_manager import SQLiteManager
from app.models import MetadataSearchHit
from app.search.normalization import extract_person_surnames, normalize_text, tokenize_normalized


class MetadataSearchService:
    """Search documents by filename, path, authors, title, and metadata fields."""

    def __init__(self, sqlite_manager: SQLiteManager, logger: logging.Logger):
        self.sqlite_manager = sqlite_manager
        self.logger = logger

    def search(self, query: str, top_k: int = 20) -> list[MetadataSearchHit]:
        """Search indexed document metadata."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        normalized_query = normalize_text(query)
        if not normalized_query:
            raise ValueError("query must not be empty")

        started = perf_counter()
        self.logger.info('Metadata search started | query="%s" top_k=%s', query, top_k)
        surnames = extract_person_surnames(query)
        terms = self._query_terms(query, surnames)
        rows = self.sqlite_manager.find_metadata_search_candidates(
            raw_query=query,
            normalized_query=normalized_query,
            terms=terms,
            limit=max(top_k * 10, 50),
        )

        hits = [self._score_row(row, normalized_query, terms, surnames) for row in rows]
        hits = [hit for hit in hits if hit.score > 0]
        hits.sort(key=lambda item: item.score, reverse=True)
        result = hits[:top_k]
        self.logger.info(
            "Metadata search finished | hits=%s time_ms=%.2f",
            len(result),
            (perf_counter() - started) * 1000,
        )
        return result

    @staticmethod
    def _query_terms(query: str, surnames: list[str]) -> list[str]:
        terms = tokenize_normalized(query, min_len=3)
        for surname in surnames:
            if surname not in terms:
                terms.append(surname)
        return terms

    def _score_row(
        self,
        row: dict[str, object],
        normalized_query: str,
        terms: list[str],
        surnames: list[str],
    ) -> MetadataSearchHit:
        file_name = str(row.get("file_name") or "")
        file_path = str(row.get("file_path") or "")
        extension = str(row.get("extension") or "")

        normalized_file_name = str(row.get("normalized_file_name") or normalize_text(file_name))
        normalized_file_path = normalize_text(file_path)
        normalized_authors = str(row.get("normalized_authors") or normalize_text(str(row.get("authors") or "")))
        normalized_title = str(row.get("normalized_title") or normalize_text(str(row.get("title") or "")))
        normalized_keywords = normalize_text(str(row.get("keywords") or ""))
        normalized_summary = normalize_text(str(row.get("summary") or ""))
        normalized_first_page = normalize_text(str(row.get("first_page_text") or ""))

        matched_fields: list[str] = []
        filename_raw = self._filename_score(normalized_query, terms, normalized_file_name, normalized_file_path)
        if filename_raw > 0:
            matched_fields.append("file_name" if self._contains_any(terms, normalized_file_name) else "file_path")

        metadata_raw = 0.0
        author_terms = surnames or [term for term in terms if len(term) >= 4]
        author_matches = [term for term in author_terms if term in normalized_authors]
        if author_matches:
            metadata_raw += min(1.8, 0.9 * len(author_matches))
            matched_fields.append("authors")

        if self._phrase_or_terms_match(normalized_query, terms, normalized_title):
            metadata_raw += 0.8
            matched_fields.append("title")

        if self._phrase_or_terms_match(normalized_query, terms, normalized_keywords):
            metadata_raw += 0.5
            matched_fields.append("keywords")

        if self._phrase_or_terms_match(normalized_query, terms, normalized_summary):
            metadata_raw += 0.25
            matched_fields.append("summary")

        if self._phrase_or_terms_match(normalized_query, terms, normalized_first_page):
            metadata_raw += 0.3
            matched_fields.append("first_page_text")

        metadata_score = min(metadata_raw / 2.6, 1.0)
        filename_score = min(filename_raw, 1.0)
        score = max(metadata_score, filename_score, (metadata_score * 0.8 + filename_score * 0.2))

        return MetadataSearchHit(
            document_id=int(row["document_id"]),
            file_path=file_path,
            file_name=file_name,
            extension=extension,
            score=score,
            metadata_score=metadata_score,
            filename_score=filename_score,
            matched_fields=self._deduplicate(matched_fields),
        )

    @staticmethod
    def _filename_score(
        normalized_query: str,
        terms: list[str],
        normalized_file_name: str,
        normalized_file_path: str,
    ) -> float:
        if not normalized_file_name and not normalized_file_path:
            return 0.0

        score = 0.0
        if normalized_query == normalized_file_name:
            score = max(score, 1.0)
        if normalized_query and normalized_query in normalized_file_name:
            score = max(score, 0.8)
        if normalized_file_name and normalized_file_name in normalized_query:
            score = max(score, 0.7)

        file_name_matches = sum(1 for term in terms if term in normalized_file_name)
        path_matches = sum(1 for term in terms if term in normalized_file_path)
        if terms:
            score = max(score, min(0.8, file_name_matches / len(terms)))
            score = max(score, min(0.5, path_matches / len(terms) * 0.5))
        return score

    @staticmethod
    def _phrase_or_terms_match(normalized_query: str, terms: list[str], field: str) -> bool:
        if not field:
            return False
        if normalized_query and normalized_query in field:
            return True
        return any(term in field for term in terms)

    @staticmethod
    def _contains_any(terms: list[str], field: str) -> bool:
        return any(term in field for term in terms)

    @staticmethod
    def _deduplicate(values: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result

