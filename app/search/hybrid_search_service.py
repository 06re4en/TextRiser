"""Hybrid document search over metadata, SQLite FTS5, and vector retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from time import perf_counter

from app.db.sqlite_manager import SQLiteManager
from app.document_search_service import DocumentSearchService
from app.models import (
    FtsSearchHit,
    HybridSearchResponse,
    HybridSearchResult,
    MetadataSearchHit,
    SearchResult,
)
from app.search.fts_search_service import FtsSearchService
from app.search.metadata_search_service import MetadataSearchService
from app.search.normalization import normalize_text
from app.search.query_analyzer import QueryAnalysis, QueryAnalyzer


@dataclass
class _Candidate:
    document_id: int
    file_path: str = ""
    file_name: str = ""
    extension: str = ""
    vector_score: float = 0.0
    keyword_score: float = 0.0
    metadata_score: float = 0.0
    filename_score: float = 0.0
    matched_fields: set[str] = field(default_factory=set)
    best_chunk: SearchResult | None = None


class HybridSearchService:
    """Merge independent document search channels into one ranked response."""

    def __init__(
        self,
        *,
        metadata_search_service: MetadataSearchService,
        fts_search_service: FtsSearchService,
        document_search_service: DocumentSearchService,
        sqlite_manager: SQLiteManager,
        logger: logging.Logger,
        query_analyzer: QueryAnalyzer | None = None,
    ):
        self.metadata_search_service = metadata_search_service
        self.fts_search_service = fts_search_service
        self.document_search_service = document_search_service
        self.sqlite_manager = sqlite_manager
        self.logger = logger
        self.query_analyzer = query_analyzer or QueryAnalyzer()

    def search(
        self,
        query: str,
        top_k_docs: int = 5,
        top_k_chunks: int = 30,
        use_llm: bool = False,
        top_n_docs: int | None = None,
    ) -> HybridSearchResponse:
        """Run metadata, FTS, and vector search and return merged documents."""
        if top_n_docs is not None:
            top_k_docs = top_n_docs
        query = self._validate_query(query)
        if top_k_docs <= 0:
            raise ValueError("top_k_docs must be greater than 0")
        if top_k_chunks <= 0:
            raise ValueError("top_k_chunks must be greater than 0")

        started = perf_counter()
        self.logger.info(
            'Hybrid search started | query="%s" top_k_docs=%s top_k_chunks=%s',
            query,
            top_k_docs,
            top_k_chunks,
        )
        analysis = self.query_analyzer.analyze(query, use_llm=use_llm)
        intent = analysis.intent
        self.logger.info(
            "Query intent detected | intent=%s confidence=%.2f classifier=%s "
            "weights=vector:%.2f,keyword:%.2f,metadata:%.2f,filename:%.2f "
            "pools=metadata:%s,fts:%s,vector_docs:%s signals=%s",
            intent.value,
            analysis.confidence,
            analysis.classifier,
            analysis.scoring_profile.vector_weight,
            analysis.scoring_profile.keyword_weight,
            analysis.scoring_profile.metadata_weight,
            analysis.scoring_profile.filename_weight,
            analysis.scoring_profile.metadata_top_k,
            analysis.scoring_profile.fts_top_k,
            analysis.scoring_profile.vector_top_k_docs,
            ",".join(analysis.signals),
        )

        metadata_hits = self._metadata_search(query=query, top_k=analysis.scoring_profile.metadata_top_k)
        fts_hits = self._fts_search(query=query, top_k=analysis.scoring_profile.fts_top_k)
        vector_documents = self._vector_search(
            query=query,
            top_k_docs=max(top_k_docs * 4, analysis.scoring_profile.vector_top_k_docs),
            top_k_chunks=top_k_chunks,
        )

        candidates: dict[int, _Candidate] = {}
        self._merge_metadata_hits(candidates, metadata_hits)
        self._merge_fts_hits(candidates, fts_hits)
        self._merge_vector_documents(candidates, vector_documents)
        self.logger.info("Candidates merged | candidates=%s", len(candidates))

        results = self._score_candidates(candidates, analysis)
        results.sort(key=lambda item: item.score, reverse=True)
        top_results = results[:top_k_docs]
        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.info(
            "Hybrid scoring finished | final_docs=%s",
            len(top_results),
        )
        self.logger.info(
            "Hybrid search finished | query=%r intent=%s top_k_docs=%s top_k_chunks=%s "
            "metadata_hits=%s fts_hits=%s vector_hits=%s final_docs=%s time_ms=%.2f",
            query,
            intent.value,
            top_k_docs,
            top_k_chunks,
            len(metadata_hits),
            len(fts_hits),
            len(vector_documents),
            len(top_results),
            elapsed_ms,
        )
        return HybridSearchResponse(
            query=query,
            intent=intent.value,
            total_documents=len(top_results),
            time_ms=elapsed_ms,
            documents=top_results,
        )

    @staticmethod
    def _validate_query(query: str) -> str:
        if query is None:
            raise ValueError("query must not be empty")
        normalized = " ".join(query.strip().split())
        if not normalized:
            raise ValueError("query must not be empty")
        return normalized

    def _metadata_search(self, *, query: str, top_k: int) -> list[MetadataSearchHit]:
        try:
            self.logger.info("Metadata search started")
            hits = self.metadata_search_service.search(query, top_k=top_k)
            self.logger.info("Metadata search finished | hits=%s", len(hits))
            return hits
        except Exception:
            self.logger.exception("Metadata search failed")
            return []

    def _fts_search(self, *, query: str, top_k: int) -> list[FtsSearchHit]:
        try:
            self.logger.info("FTS search started")
            hits = self.fts_search_service.search(query, top_k=top_k)
            self.logger.info("FTS search finished | hits=%s", len(hits))
            return hits
        except Exception:
            self.logger.exception("FTS search failed")
            return []

    def _vector_search(self, *, query: str, top_k_docs: int, top_k_chunks: int):
        try:
            self.logger.info("Vector search started")
            response = self.document_search_service.search(
                query=query,
                top_k_chunks=top_k_chunks,
                top_n_docs=top_k_docs,
            )
            self.logger.info("Vector search finished | documents=%s chunks=%s", response.total_documents, response.total_chunks)
            return response.documents
        except Exception:
            self.logger.exception("Vector search failed")
            return []

    def _merge_metadata_hits(self, candidates: dict[int, _Candidate], hits: list[MetadataSearchHit]) -> None:
        for hit in hits:
            candidate = self._candidate(candidates, hit.document_id)
            self._fill_document_fields(candidate, hit.file_path, hit.file_name, hit.extension)
            candidate.metadata_score = max(candidate.metadata_score, hit.metadata_score)
            candidate.filename_score = max(candidate.filename_score, hit.filename_score)
            candidate.matched_fields.update(hit.matched_fields)

    def _merge_fts_hits(self, candidates: dict[int, _Candidate], hits: list[FtsSearchHit]) -> None:
        for hit in hits:
            candidate = self._candidate(candidates, hit.document_id)
            self._fill_document_fields(candidate, hit.file_path, hit.file_name, hit.extension)
            candidate.keyword_score = max(candidate.keyword_score, hit.score)
            candidate.matched_fields.update(hit.matched_fields)
            if candidate.best_chunk is None and hit.snippet:
                candidate.best_chunk = SearchResult(
                    chunk_id=f"fts-{hit.document_id}",
                    document_id=str(hit.document_id),
                    file_path=hit.file_path,
                    file_name=hit.file_name,
                    extension=hit.extension,
                    chunk_index=0,
                    text=hit.snippet,
                    score=max(0.0, 1.0 - hit.score),
                )

    def _merge_vector_documents(self, candidates: dict[int, _Candidate], documents: list[object]) -> None:
        for document in documents:
            document_id = int(getattr(document, "document_id"))
            candidate = self._candidate(candidates, document_id)
            self._fill_document_fields(
                candidate,
                str(getattr(document, "file_path", "")),
                str(getattr(document, "file_name", "")),
                str(getattr(document, "extension", "")),
            )
            candidate.vector_score = max(candidate.vector_score, float(getattr(document, "score", 0.0)))
            best_chunk = getattr(document, "best_chunk", None)
            if best_chunk is not None:
                candidate.best_chunk = best_chunk
            if candidate.vector_score > 0:
                candidate.matched_fields.add("vector")

    def _score_candidates(self, candidates: dict[int, _Candidate], analysis: QueryAnalysis) -> list[HybridSearchResult]:
        profile = analysis.scoring_profile
        vector_weight = profile.vector_weight
        keyword_weight = profile.keyword_weight
        metadata_weight = profile.metadata_weight
        filename_weight = profile.filename_weight
        results: list[HybridSearchResult] = []
        for candidate in candidates.values():
            self._ensure_document_fields(candidate)
            score = (
                vector_weight * candidate.vector_score
                + keyword_weight * candidate.keyword_score
                + metadata_weight * candidate.metadata_score
                + filename_weight * candidate.filename_score
            )
            score = min(score + self._entity_boost(candidate, analysis), 1.0)
            if score <= 0:
                continue
            results.append(
                HybridSearchResult(
                    document_id=candidate.document_id,
                    file_path=candidate.file_path,
                    file_name=candidate.file_name,
                    extension=candidate.extension,
                    score=min(score, 1.0),
                    vector_score=min(candidate.vector_score, 1.0),
                    keyword_score=min(candidate.keyword_score, 1.0),
                    metadata_score=min(candidate.metadata_score, 1.0),
                    filename_score=min(candidate.filename_score, 1.0),
                    matched_reason=self._matched_reason(candidate),
                    best_chunk=candidate.best_chunk,
                )
            )
        return results

    @staticmethod
    def _entity_boost(candidate: _Candidate, analysis: QueryAnalysis) -> float:
        entities = analysis.entities
        if not entities.lab_numbers and not entities.quoted_phrases and not entities.title_phrases and not entities.discipline_terms:
            return 0.0

        haystack = " ".join(
            filter(
                None,
                [
                    candidate.file_name,
                    candidate.file_path,
                    candidate.best_chunk.text if candidate.best_chunk is not None else "",
                ],
            )
        )
        normalized = normalize_text(haystack)
        boost = 0.0
        for lab_number in entities.lab_numbers:
            if f"№{lab_number}" in haystack or f" {lab_number} " in f" {normalized} ":
                boost += 0.04
                break
        for phrase in [*entities.quoted_phrases, *entities.title_phrases]:
            if phrase and phrase in normalized:
                boost += 0.08
                break
        for discipline in entities.discipline_terms:
            terms = [term for term in discipline.split() if len(term) > 3]
            if terms and sum(1 for term in terms if term in normalized) / len(terms) >= 0.6:
                boost += 0.05
                break
        return min(boost, 0.15)

    @staticmethod
    def _candidate(candidates: dict[int, _Candidate], document_id: int) -> _Candidate:
        if document_id not in candidates:
            candidates[document_id] = _Candidate(document_id=document_id)
        return candidates[document_id]

    @staticmethod
    def _fill_document_fields(candidate: _Candidate, file_path: str, file_name: str, extension: str) -> None:
        candidate.file_path = candidate.file_path or file_path
        candidate.file_name = candidate.file_name or file_name
        candidate.extension = candidate.extension or extension

    def _ensure_document_fields(self, candidate: _Candidate) -> None:
        if candidate.file_path and candidate.file_name:
            return
        document = self.sqlite_manager.get_document_by_id(candidate.document_id)
        if not document:
            return
        candidate.file_path = candidate.file_path or str(document.get("file_path") or "")
        candidate.file_name = candidate.file_name or str(document.get("file_name") or "")
        candidate.extension = candidate.extension or str(document.get("extension") or "")

    @staticmethod
    def _matched_reason(candidate: _Candidate) -> str:
        reasons: list[str] = []
        fields = candidate.matched_fields
        if "authors" in fields:
            reasons.append("найдено совпадение по автору")
        if "title" in fields:
            reasons.append("найдено совпадение по названию")
        if "file_name" in fields:
            reasons.append("найдено совпадение по имени файла")
        if "file_path" in fields:
            reasons.append("найдено совпадение по пути")
        if "keywords" in fields:
            reasons.append("найдено совпадение по ключевым словам")
        if {"summary", "first_page_text", "full_text"} & fields:
            reasons.append("найдено совпадение по тексту документа")
        if "vector" in fields:
            reasons.append("найден семантически близкий фрагмент")
        if not reasons:
            reasons.append("найдено частичное совпадение")
        return "; ".join(reasons)
