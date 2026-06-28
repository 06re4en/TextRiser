"""CLI script for launching indexing pipeline."""

from __future__ import annotations

from pathlib import Path
import argparse
import inspect
import json
import logging
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.sqlite_manager import SQLiteManager
from app.discovery.file_scanner import FileScanner
from app.embeddings.embedding_service import EmbeddingService
from app.indexing.content_filter import ContentFilter
from app.indexing.index_fingerprint import IndexFingerprint
from app.indexing.indexing_service import IndexingService
from app.logging_config import setup_logging
from app.parsers.parser_factory import ParserFactory
from app.preprocessing.chunker import TextChunker
from app.preprocessing.cleaner import TextCleaner
from app.vector_store.chroma_manager import ChromaManager

DEFAULT_REAL_ROOT = Path(r"C:\Users\Danil\Обучение\ДонНТУ")
UI_PROGRESS_PREFIX = "__RAG_UI_PROGRESS__ "


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run local document indexing")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Directories to scan",
    )
    parser.add_argument(
        "--dir",
        dest="dirs",
        action="append",
        default=[],
        help="Directory to scan. Can be used multiple times.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Reindex all discovered files even if content hash is unchanged.",
    )
    parser.add_argument(
        "--clear-index",
        action="store_true",
        help="Clear SQLite and Chroma indexes before indexing.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print indexing progress every N processed files.",
    )
    parser.add_argument(
        "--scan-progress-every",
        type=int,
        default=2000,
        help="Print scanner progress every N filesystem entries.",
    )
    parser.add_argument(
        "--user-settings",
        type=Path,
        default=None,
        help="Optional UI user_settings.json path with additional indexing filters.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build dependencies and run indexing."""
    args = parse_args(argv)
    input_paths = [*args.paths, *args.dirs]
    if not input_paths:
        if DEFAULT_REAL_ROOT.exists() and DEFAULT_REAL_ROOT.is_dir():
            input_paths = [str(DEFAULT_REAL_ROOT)]
            print(f"No directory provided, using default root: {DEFAULT_REAL_ROOT}")
        else:
            print("Provide at least one directory: positional path or --dir <path>.", file=sys.stderr)
            return 2

    settings = get_settings()
    logger = setup_logging(settings.log_dir, getattr(logging, args.log_level))
    fingerprint = IndexFingerprint(
        embedding_model_name=settings.embedding_model_name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    ).digest()
    user_filters = None
    if args.user_settings is not None:
        try:
            from app.ui.user_settings import UserSettingsStore

            user_filters = UserSettingsStore(args.user_settings).settings.filters
        except Exception as exc:
            print(f"Warning: failed to load user settings filters: {exc}", file=sys.stderr)

    sqlite_manager = SQLiteManager(
        db_path=settings.sqlite_db_path,
        schema_path=Path(__file__).resolve().parents[1] / "app" / "db" / "schema.sql",
    )
    sqlite_manager.init_schema()

    scanner_kwargs = {
        "supported_extensions": settings.supported_extensions,
        "logger": logger,
        "scan_progress_every": args.scan_progress_every,
        "excluded_dir_patterns": tuple(settings.index_excluded_dirs)
        + tuple(user_filters.excluded_dirs if user_filters else ()),
        "excluded_file_names": settings.index_excluded_file_names,
        "excluded_file_globs": tuple(settings.index_excluded_file_globs)
        + tuple(user_filters.excluded_globs if user_filters else ()),
        "txt_max_file_size_bytes": settings.txt_max_file_size_mb * 1024 * 1024,
    }
    excluded_path_keywords = tuple(getattr(settings, "index_excluded_path_keywords", ())) + tuple(
        user_filters.excluded_path_keywords if user_filters else ()
    )
    excluded_file_name_keywords = tuple(getattr(settings, "index_excluded_file_name_keywords", ())) + tuple(
        user_filters.excluded_file_name_keywords if user_filters else ()
    )
    if excluded_path_keywords:
        scanner_kwargs["excluded_path_keywords"] = excluded_path_keywords
    if excluded_file_name_keywords:
        scanner_kwargs["excluded_file_name_keywords"] = excluded_file_name_keywords

    service = IndexingService(
        scanner=FileScanner(**scanner_kwargs),
        parser_factory=ParserFactory(),
        cleaner=TextCleaner(),
        chunker=TextChunker(settings.chunk_size, settings.chunk_overlap),
        sqlite_manager=sqlite_manager,
        embedding_service=EmbeddingService(settings.embedding_model_name),
        chroma_manager=ChromaManager(settings.chroma_persist_dir),
        logger=logger,
        content_filter=ContentFilter(
            include_file_names=settings.index_include_file_names,
            include_file_globs=settings.index_include_file_globs,
            min_text_length_for_index=settings.min_text_length_for_index,
            min_alpha_ratio=settings.min_alpha_ratio,
            max_line_length=settings.max_line_length,
            max_long_line_ratio=settings.max_long_line_ratio,
            max_log_line_ratio=settings.max_log_line_ratio,
            max_path_token_ratio=settings.max_path_token_ratio,
            max_repeated_line_ratio=settings.max_repeated_line_ratio,
            min_natural_language_ratio=settings.min_natural_language_ratio,
            max_entropy_score=settings.max_entropy_score,
            noise_score_threshold=settings.noise_score_threshold,
            min_non_empty_chars_hard=settings.min_non_empty_chars_hard,
            max_non_printable_ratio=settings.max_non_printable_ratio,
            max_replacement_char_ratio=settings.max_replacement_char_ratio,
        ),
        index_fingerprint=fingerprint,
        index_lock_path=getattr(settings, "index_lock_path", Path("data/index.lock")),
        use_fast_mtime_check=bool(getattr(settings, "incremental_use_fast_mtime_check", True)),
    )

    roots = [Path(path).resolve() for path in input_paths]
    if args.clear_index:
        print("Clearing previous index data (SQLite + Chroma)...")
        service.clear_index()
        print("Index cleanup completed.")

    ui_progress_enabled = os.getenv("RAG_UI_PROGRESS") == "1"

    def emit_ui_progress(payload: dict[str, object]) -> None:
        if ui_progress_enabled:
            print(UI_PROGRESS_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)

    index_kwargs = {
        "force_reindex": args.force_reindex,
        "progress_every": args.progress_every,
    }
    if ui_progress_enabled and "progress_callback" in inspect.signature(service.index_directories).parameters:
        index_kwargs["progress_callback"] = emit_ui_progress

    summary = service.index_directories(roots, **index_kwargs)

    print("Indexing summary:")
    print(f"  Found: {summary['found']}")
    print(f"  Indexed: {summary['indexed']}")
    print(f"  Skipped unchanged: {summary['skipped']}")
    print(f"  Errors: {summary['errors']}")
    print(f"  Deleted: {summary.get('deleted', 0)}")
    print(f"  New: {summary.get('new', 0)}")
    print(f"  Modified: {summary.get('modified', 0)}")
    print(f"  Unchanged: {summary.get('unchanged', 0)}")
    print(f"  Repaired: {summary.get('repaired', 0)}")
    print(f"  Config changed: {summary.get('config_changed', 0)}")
    print(f"  Content skipped: {summary.get('content_skipped', 0)}")
    print(f"  Forced: {summary.get('forced', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
