"""Shared data models for indexer pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class FileInfo:
    """Metadata about a discovered file."""

    file_path: Path
    file_name: str
    extension: str
    file_size: int
    modified_at: float


@dataclass(slots=True)
class ParseResult:
    """Unified parser output model."""

    text: str
    metadata: dict[str, str | int | float | None]
    pages_count: int | None
    parser_name: str
    status: str
    error_message: str | None = None


@dataclass(slots=True)
class Chunk:
    """Text chunk with character offsets."""

    chunk_index: int
    text: str
    char_start: int
    char_end: int


@dataclass(slots=True)
class SearchResult:
    """A single semantic search hit."""

    chunk_id: str
    document_id: str
    file_path: str
    file_name: str
    extension: str
    chunk_index: int
    text: str
    score: float


@dataclass(slots=True)
class SearchResponse:
    """Typed semantic search response."""

    query: str
    top_k: int
    results: list[SearchResult]


@dataclass(slots=True)
class DocumentMetadata:
    """Document-level metadata extracted during indexing."""

    document_id: int
    title: str | None
    authors: str | None
    keywords: str | None
    summary: str | None
    first_page_text: str | None
    normalized_file_name: str | None
    normalized_authors: str | None
    normalized_title: str | None


@dataclass(slots=True)
class MetadataSearchHit:
    """A document hit from filename/path/document metadata search."""

    document_id: int
    file_path: str
    file_name: str
    extension: str
    score: float
    metadata_score: float
    filename_score: float
    matched_fields: list[str]


@dataclass(slots=True)
class FtsSearchHit:
    """A document hit from SQLite FTS5 keyword search."""

    document_id: int
    file_path: str
    file_name: str
    extension: str
    score: float
    matched_fields: list[str]
    snippet: str | None = None


@dataclass(slots=True)
class DocumentResult:
    """Aggregated semantic search result on document level."""

    document_id: int
    file_path: str
    file_name: str
    extension: str
    score: float
    matched_chunks: list[SearchResult]
    best_chunk: SearchResult


@dataclass(slots=True)
class DocumentSearchResponse:
    """Typed document-level search response."""

    query: str
    documents: list[DocumentResult]
    total_documents: int
    total_chunks: int
    time_ms: float


@dataclass(slots=True)
class HybridSearchResult:
    """Document-level result merged from vector, keyword, and metadata channels."""

    document_id: int
    file_path: str
    file_name: str
    extension: str
    score: float
    vector_score: float
    keyword_score: float
    metadata_score: float
    filename_score: float
    matched_reason: str
    best_chunk: SearchResult | None


@dataclass(slots=True)
class HybridSearchResponse:
    """Typed hybrid search response."""

    query: str
    intent: str
    total_documents: int
    time_ms: float
    documents: list[HybridSearchResult]


@dataclass(slots=True)
class ContextChunk:
    """Chunk selected for LLM context construction."""

    document_id: int
    chunk_id: int
    file_path: str
    file_name: str
    extension: str
    chunk_index: int
    text: str
    relevance_score: float
    is_best_chunk: bool = False


@dataclass(slots=True)
class LLMGenerationResult:
    """Typed response from local LLM generation backend."""

    text: str
    model_name: str
    prompt_tokens_estimate: int | None = None
    completion_tokens_estimate: int | None = None
    finish_reason: str | None = None


@dataclass(slots=True)
class AnswerResponse:
    """End-to-end answer generation response."""

    query: str
    answer: str
    total_documents: int
    total_chunks_used: int
    documents: list[DocumentResult | HybridSearchResult]
    used_chunks: list[ContextChunk]
    model_name: str | None
    search_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    warning: str | None = None
