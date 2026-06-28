"""Backend service factories used by UI workers."""

from __future__ import annotations

from pathlib import Path
import logging

from app.answer_generation_service import AnswerGenerationService
from app.config import Settings, get_settings
from app.context_builder import ContextBuilder
from app.db.sqlite_manager import SQLiteManager
from app.discovery.file_scanner import FileScanner
from app.document_aggregator import DocumentAggregator
from app.document_search_service import DocumentSearchService
from app.embeddings.embedding_service import EmbeddingService
from app.indexing.content_filter import ContentFilter
from app.indexing.index_fingerprint import IndexFingerprint
from app.indexing.indexing_service import IndexingService
from app.llm_service import OllamaLLMService
from app.logging_config import setup_logging
from app.parsers.parser_factory import ParserFactory
from app.preprocessing.chunker import TextChunker
from app.preprocessing.cleaner import TextCleaner
from app.prompt_builder import PromptBuilder
from app.retrieval_service import RetrievalService
from app.search.fts_search_service import FtsSearchService
from app.search.hybrid_search_service import HybridSearchService
from app.search.metadata_search_service import MetadataSearchService
from app.search.query_analyzer import QueryAnalyzer
from app.ui.user_settings import UserFilters, UserSettings
from app.vector_store.chroma_manager import ChromaManager

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = PROJECT_ROOT / "app" / "db" / "schema.sql"


def build_logger(settings: Settings | None = None, level: int = logging.INFO) -> logging.Logger:
    app_settings = settings or get_settings()
    return setup_logging(app_settings.log_dir, level)


def build_indexing_service(
    user_settings: UserSettings | None = None,
    settings: Settings | None = None,
    logger: logging.Logger | None = None,
) -> IndexingService:
    """Create the indexing backend with UI-provided filters."""
    app_settings = settings or get_settings()
    app_logger = logger or build_logger(app_settings)
    filters = user_settings.filters if user_settings is not None else UserFilters()

    sqlite_manager = SQLiteManager(
        db_path=app_settings.sqlite_db_path,
        schema_path=SCHEMA_PATH,
    )
    sqlite_manager.init_schema()
    fingerprint = IndexFingerprint(
        embedding_model_name=app_settings.embedding_model_name,
        chunk_size=app_settings.chunk_size,
        chunk_overlap=app_settings.chunk_overlap,
    ).digest()

    return IndexingService(
        scanner=FileScanner(
            app_settings.supported_extensions,
            logger=app_logger,
            excluded_dir_patterns=tuple(app_settings.index_excluded_dirs) + tuple(filters.excluded_dirs),
            excluded_file_names=app_settings.index_excluded_file_names,
            excluded_file_globs=tuple(app_settings.index_excluded_file_globs) + tuple(filters.excluded_globs),
            excluded_path_keywords=tuple(getattr(app_settings, "index_excluded_path_keywords", ()))
            + tuple(filters.excluded_path_keywords),
            excluded_file_name_keywords=tuple(getattr(app_settings, "index_excluded_file_name_keywords", ()))
            + tuple(filters.excluded_file_name_keywords),
            txt_max_file_size_bytes=app_settings.txt_max_file_size_mb * 1024 * 1024,
        ),
        parser_factory=ParserFactory(),
        cleaner=TextCleaner(),
        chunker=TextChunker(app_settings.chunk_size, app_settings.chunk_overlap),
        sqlite_manager=sqlite_manager,
        embedding_service=EmbeddingService(app_settings.embedding_model_name),
        chroma_manager=ChromaManager(app_settings.chroma_persist_dir),
        logger=app_logger,
        content_filter=ContentFilter(
            include_file_names=app_settings.index_include_file_names,
            include_file_globs=app_settings.index_include_file_globs,
            min_text_length_for_index=app_settings.min_text_length_for_index,
            min_alpha_ratio=app_settings.min_alpha_ratio,
            max_line_length=app_settings.max_line_length,
            max_long_line_ratio=app_settings.max_long_line_ratio,
            max_log_line_ratio=app_settings.max_log_line_ratio,
            max_path_token_ratio=app_settings.max_path_token_ratio,
            max_repeated_line_ratio=app_settings.max_repeated_line_ratio,
            min_natural_language_ratio=app_settings.min_natural_language_ratio,
            max_entropy_score=app_settings.max_entropy_score,
            noise_score_threshold=app_settings.noise_score_threshold,
            min_non_empty_chars_hard=app_settings.min_non_empty_chars_hard,
            max_non_printable_ratio=app_settings.max_non_printable_ratio,
            max_replacement_char_ratio=app_settings.max_replacement_char_ratio,
        ),
        index_fingerprint=fingerprint,
        index_lock_path=app_settings.index_lock_path,
        use_fast_mtime_check=app_settings.incremental_use_fast_mtime_check,
    )


def build_answer_generation_service(
    settings: Settings | None = None,
    logger: logging.Logger | None = None,
) -> AnswerGenerationService:
    """Create the full RAG answer generation backend."""
    app_settings = settings or get_settings()
    app_logger = logger or build_logger(app_settings)

    chroma_manager = ChromaManager(app_settings.chroma_persist_dir)
    retrieval_service = RetrievalService(
        embedding_service=EmbeddingService(app_settings.embedding_model_name),
        chroma_manager=chroma_manager,
        logger=app_logger,
    )
    sqlite_manager = SQLiteManager(
        db_path=app_settings.sqlite_db_path,
        schema_path=SCHEMA_PATH,
    )
    sqlite_manager.init_schema()
    aggregator = DocumentAggregator(sqlite_manager=sqlite_manager, logger=app_logger)
    document_search_service = DocumentSearchService(
        retrieval_service=retrieval_service,
        aggregator=aggregator,
        logger=app_logger,
    )
    if app_settings.llm_backend.lower() != "ollama":
        raise RuntimeError(f"Неподдерживаемый LLM_BACKEND: {app_settings.llm_backend}")

    llm_service = OllamaLLMService(
        base_url=app_settings.ollama_base_url,
        model_name=app_settings.llm_model_name,
        request_timeout_sec=app_settings.llm_request_timeout_sec,
        logger=app_logger,
        ollama_num_gpu=app_settings.ollama_num_gpu,
        ollama_main_gpu=app_settings.ollama_main_gpu,
        ollama_num_thread=app_settings.ollama_num_thread,
        ollama_keep_alive=app_settings.ollama_keep_alive,
        ollama_num_ctx=app_settings.ollama_num_ctx,
        ollama_num_batch=app_settings.ollama_num_batch,
    )
    hybrid_search_service = HybridSearchService(
        metadata_search_service=MetadataSearchService(sqlite_manager=sqlite_manager, logger=app_logger),
        fts_search_service=FtsSearchService(sqlite_manager=sqlite_manager, logger=app_logger),
        document_search_service=document_search_service,
        sqlite_manager=sqlite_manager,
        logger=app_logger,
        query_analyzer=QueryAnalyzer(llm_service=llm_service),
    )
    return AnswerGenerationService(
        document_search_service=hybrid_search_service,
        context_builder=ContextBuilder(logger=app_logger),
        prompt_builder=PromptBuilder(response_language=app_settings.rag_response_language),
        llm_service=llm_service,
        logger=app_logger,
        llm_temperature=app_settings.llm_temperature,
        llm_max_tokens=app_settings.llm_max_tokens,
    )
