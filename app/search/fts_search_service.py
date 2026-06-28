"""SQLite FTS5 keyword search service."""

from __future__ import annotations

import logging
import sqlite3
from time import perf_counter

from app.db.sqlite_manager import SQLiteManager
from app.models import FtsSearchHit
from app.search.normalization import extract_person_surnames, normalize_text, tokenize_normalized


class FtsSearchService:
    """Search documents through the SQLite FTS5 index."""

    def __init__(self, sqlite_manager: SQLiteManager, logger: logging.Logger):
        self.sqlite_manager = sqlite_manager
        self.logger = logger

    def search(self, query: str, top_k: int = 30) -> list[FtsSearchHit]:
        """Search the FTS5 document index and return document-level hits."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not normalize_text(query):
            raise ValueError("query must not be empty")

        started = perf_counter()
        self.logger.info('FTS search started | query="%s" top_k=%s', query, top_k)
        terms = self._query_terms(query)
        if not terms:
            return []

        match_query = self._build_match_query(terms)
        try:
            rows = self.sqlite_manager.search_fts(match_query, limit=max(top_k * 2, 50))
        except sqlite3.Error as exc:
            self.logger.warning("FTS MATCH failed, falling back to LIKE | error=%s", exc)
            rows = self.sqlite_manager.search_fts_like(terms, limit=max(top_k * 2, 50))

        hits = [self._score_row(row, terms) for row in rows]
        hits = [hit for hit in hits if hit.score > 0]
        hits.sort(key=lambda item: item.score, reverse=True)
        result = hits[:top_k]
        self.logger.info(
            "FTS search finished | hits=%s time_ms=%.2f",
            len(result),
            (perf_counter() - started) * 1000,
        )
        return result

    @staticmethod
    def _query_terms(query: str) -> list[str]:
        terms = tokenize_normalized(query, min_len=2)
        for surname in extract_person_surnames(query):
            if surname not in terms:
                terms.append(surname)
        return terms

    @staticmethod
    def _build_match_query(terms: list[str]) -> str:
        return " OR ".join(f"{term}*" for term in terms)

    def _score_row(self, row: dict[str, object], terms: list[str]) -> FtsSearchHit:
        fields = {
            "file_name": normalize_text(str(row.get("file_name") or "")),
            "file_path": normalize_text(str(row.get("file_path") or "")),
            "title": normalize_text(str(row.get("title") or "")),
            "authors": normalize_text(str(row.get("authors") or "")),
            "keywords": normalize_text(str(row.get("keywords") or "")),
            "summary": normalize_text(str(row.get("summary") or "")),
            "first_page_text": normalize_text(str(row.get("first_page_text") or "")),
            "full_text": normalize_text(str(row.get("full_text") or "")),
        }
        field_weights = {
            "file_name": 0.8,
            "file_path": 0.4,
            "title": 0.8,
            "authors": 0.9,
            "keywords": 0.7,
            "summary": 0.4,
            "first_page_text": 0.5,
            "full_text": 0.3,
        }

        matched_fields: list[str] = []
        raw_score = 0.0
        for field_name, field_text in fields.items():
            if not field_text:
                continue
            matches = sum(1 for term in terms if term in field_text)
            if not matches:
                continue
            matched_fields.append(field_name)
            coverage = matches / max(len(terms), 1)
            raw_score += field_weights[field_name] * coverage

        score = min(raw_score / 1.8, 1.0)
        return FtsSearchHit(
            document_id=int(row["document_id"]),
            file_path=str(row.get("file_path") or ""),
            file_name=str(row.get("file_name") or ""),
            extension=str(row.get("extension") or ""),
            score=score,
            matched_fields=self._deduplicate(matched_fields),
            snippet=self._format_snippet(str(row.get("snippet") or "")),
        )

    @staticmethod
    def _format_snippet(snippet: str, limit: int = 320) -> str | None:
        normalized = " ".join(snippet.split())
        if not normalized:
            return None
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 3] + "..."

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

