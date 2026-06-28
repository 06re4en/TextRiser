"""Document indexing service orchestrating the full pipeline."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import logging
from time import perf_counter
from typing import Callable

from app.db.sqlite_manager import SQLiteManager
from app.discovery.file_scanner import FileScanner
from app.embeddings.embedding_service import EmbeddingService
from app.indexing.content_filter import ContentFilter
from app.indexing.incremental_planner import IncrementalIndexPlanner, IndexAction, IndexPlanItem
from app.indexing.index_fingerprint import IndexFingerprint
from app.indexing.index_lock import IndexLock
from app.parsers.parser_factory import ParserFactory
from app.preprocessing.chunker import TextChunker
from app.preprocessing.cleaner import TextCleaner
from app.search.metadata_extractor import extract_document_metadata
from app.utils.file_hash import compute_sha256
from app.vector_store.chroma_manager import ChromaManager

ProgressCallback = Callable[[dict[str, object]], None]


class IndexingService:
    """Coordinates scan, parse, preprocess, and persistence pipeline."""

    def __init__(
        self,
        scanner: FileScanner,
        parser_factory: ParserFactory,
        cleaner: TextCleaner,
        chunker: TextChunker,
        sqlite_manager: SQLiteManager,
        embedding_service: EmbeddingService,
        chroma_manager: ChromaManager,
        logger: logging.Logger,
        content_filter: ContentFilter | None = None,
        index_fingerprint: str | None = None,
        index_lock_path: Path | None = None,
        use_fast_mtime_check: bool = True,
    ):
        """Initialize all indexing dependencies."""
        self.scanner = scanner
        self.parser_factory = parser_factory
        self.cleaner = cleaner
        self.chunker = chunker
        self.sqlite_manager = sqlite_manager
        self.embedding_service = embedding_service
        self.chroma_manager = chroma_manager
        self.logger = logger
        self.content_filter = content_filter
        self.index_fingerprint = index_fingerprint or self._fallback_index_fingerprint()
        self.index_lock_path = Path(index_lock_path) if index_lock_path is not None else None
        self.use_fast_mtime_check = use_fast_mtime_check

    def _fallback_index_fingerprint(self) -> str:
        model_name = str(getattr(self.embedding_service, "model_name", "unknown") or "unknown")
        return IndexFingerprint(
            embedding_model_name=model_name,
            chunk_size=int(getattr(self.chunker, "chunk_size", 0) or 0),
            chunk_overlap=int(getattr(self.chunker, "chunk_overlap", 0) or 0),
        ).digest()

    def clear_index(self) -> None:
        """Clear both SQLite and Chroma indexes."""
        self.logger.info("Manual index cleanup started")
        self.chroma_manager.clear_index_data()
        self.sqlite_manager.clear_index_data()
        self.logger.info("Manual index cleanup finished")

    def index_directories(
        self,
        roots: list[Path],
        force_reindex: bool = False,
        progress_every: int = 25,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, int]:
        """Run indexing pipeline for given root directories."""
        if self.index_lock_path is None:
            lock_context = nullcontext()
        else:
            lock_context = IndexLock(self.index_lock_path)
        with lock_context:
            return self._index_directories_locked(
                roots=roots,
                force_reindex=force_reindex,
                progress_every=progress_every,
                progress_callback=progress_callback,
            )

    def _index_directories_locked(
        self,
        *,
        roots: list[Path],
        force_reindex: bool,
        progress_every: int,
        progress_callback: ProgressCallback | None,
    ) -> dict[str, int]:
        if progress_every <= 0:
            raise ValueError("progress_every must be greater than 0")

        self.logger.info("Indexing started")
        started = perf_counter()
        summary = self._empty_summary()
        self._emit_progress(
            progress_callback,
            {
                "phase": "started",
                "processed": 0,
                "total": 0,
                "summary": summary.copy(),
            },
        )

        normalized_roots = [root.resolve() for root in roots]
        files = self.scanner.scan(normalized_roots)
        summary["found"] = len(files)
        self.logger.info("Discovered files: %d", len(files))

        planner = IncrementalIndexPlanner(
            sqlite_manager=self.sqlite_manager,
            chroma_manager=self.chroma_manager,
            index_fingerprint=self.index_fingerprint,
            logger=self.logger,
            use_fast_mtime_check=self.use_fast_mtime_check,
        )
        plan = planner.build_plan(
            roots=normalized_roots,
            files=files,
            force_reindex=force_reindex,
        )
        total_items = len(plan.items)

        self._emit_progress(
            progress_callback,
            {
                "phase": "scan_finished",
                "processed": 0,
                "total": total_items,
                "summary": summary.copy(),
            },
        )

        processed = 0
        for item in plan.deleted_items:
            processed += 1
            self._process_deleted_item(
                item=item,
                processed=processed,
                total=total_items,
                summary=summary,
                started=started,
                progress_every=progress_every,
                progress_callback=progress_callback,
            )

        for item in plan.unchanged_items:
            processed += 1
            self._process_unchanged_item(
                item=item,
                processed=processed,
                total=total_items,
                summary=summary,
                started=started,
                progress_every=progress_every,
                progress_callback=progress_callback,
            )

        for item in plan.files_to_process:
            processed += 1
            self._increment_action_counter(summary, item.action)
            file_info = item.file_info
            assert file_info is not None
            self.logger.info("Processing file (%s/%s): %s", processed, total_items, file_info.file_path)
            self._emit_progress(
                progress_callback,
                {
                    "phase": "processing",
                    "action": item.action.value,
                    "reason": item.reason,
                    "status": self._processing_status(item.action),
                    "processed": processed - 1,
                    "total": total_items,
                    "file_path": str(file_info.file_path),
                    "summary": summary.copy(),
                },
            )

            result = self._process_file_item(item, summary)
            self._log_progress(processed, total_items, summary, started, progress_every)
            self._emit_progress(
                progress_callback,
                {
                    "phase": "progress",
                    "action": result["action"],
                    "reason": result["reason"],
                    "status": result["status"],
                    "processed": processed,
                    "total": total_items,
                    "file_path": str(file_info.file_path),
                    "document_id": result.get("document_id"),
                    "summary": summary.copy(),
                },
            )

        self.logger.info("Indexing completed: %s", summary)
        self._emit_progress(
            progress_callback,
            {
                "phase": "finished",
                "processed": total_items,
                "total": total_items,
                "summary": summary.copy(),
            },
        )
        return summary

    def _process_deleted_item(
        self,
        *,
        item: IndexPlanItem,
        processed: int,
        total: int,
        summary: dict[str, int],
        started: float,
        progress_every: int,
        progress_callback: ProgressCallback | None,
    ) -> None:
        stored_document = item.stored_document or {}
        document_id = int(stored_document["document_id"])
        file_path = str(stored_document.get("file_path", "") or "")
        action = IndexAction.DELETED.value
        reason = item.reason
        status = "removed"
        try:
            self.chroma_manager.delete_document_chunks(document_id)
            self.sqlite_manager.delete_document(document_id)
            summary["deleted"] += 1
            self.logger.info("Removed deleted file from index: %s", file_path)
        except Exception as exc:  # pragma: no cover
            summary["errors"] += 1
            status = "error"
            reason = str(exc)
            self.logger.error("Failed to remove deleted file %s: %s", file_path, exc)

        self._log_progress(processed, total, summary, started, progress_every)
        self._emit_progress(
            progress_callback,
            {
                "phase": "progress",
                "action": action,
                "reason": reason,
                "status": status,
                "processed": processed,
                "total": total,
                "file_path": file_path,
                "document_id": document_id,
                "summary": summary.copy(),
            },
        )

    def _process_unchanged_item(
        self,
        *,
        item: IndexPlanItem,
        processed: int,
        total: int,
        summary: dict[str, int],
        started: float,
        progress_every: int,
        progress_callback: ProgressCallback | None,
    ) -> None:
        file_info = item.file_info
        stored_document = item.stored_document or {}
        assert file_info is not None
        document_id = int(stored_document["document_id"])
        reason = item.reason
        status = "skip"
        try:
            self.sqlite_manager.mark_document_checked(
                document_id=document_id,
                file_size=file_info.file_size,
                modified_at=file_info.modified_at,
                content_hash=item.current_hash,
                reason=reason,
            )
            summary["skipped"] += 1
            summary["unchanged"] += 1
            self.logger.info("Skipping unchanged file: %s | reason=%s", file_info.file_path, reason)
        except Exception as exc:  # pragma: no cover
            summary["errors"] += 1
            status = "error"
            reason = str(exc)
            self.logger.error("Failed to mark unchanged file %s: %s", file_info.file_path, exc)

        self._log_progress(processed, total, summary, started, progress_every)
        self._emit_progress(
            progress_callback,
            {
                "phase": "progress",
                "action": IndexAction.UNCHANGED.value,
                "reason": reason,
                "status": status,
                "processed": processed,
                "total": total,
                "file_path": str(file_info.file_path),
                "document_id": document_id,
                "summary": summary.copy(),
            },
        )

    def _process_file_item(self, item: IndexPlanItem, summary: dict[str, int]) -> dict[str, object]:
        file_info = item.file_info
        assert file_info is not None
        document_id: int | None = None
        if item.stored_document and item.stored_document.get("document_id") is not None:
            document_id = int(item.stored_document["document_id"])

        try:
            content_hash = item.current_hash or compute_sha256(file_info.file_path)
            parser = self.parser_factory.get_parser(file_info.extension)
            parse_result = parser.parse(file_info.file_path)

            if parse_result.status != "success":
                document_id = self.sqlite_manager.upsert_document(
                    file_path=str(file_info.file_path),
                    file_name=file_info.file_name,
                    extension=file_info.extension,
                    file_size=file_info.file_size,
                    modified_at=file_info.modified_at,
                    content_hash=content_hash,
                    parse_status="error",
                    parser_name=parse_result.parser_name,
                    text_length=0,
                    chunks_count=0,
                    error_message=parse_result.error_message,
                    index_status="error",
                    skip_reason=None,
                    index_fingerprint=self.index_fingerprint,
                    needs_repair=0,
                    last_planned_action=item.action.value,
                )
                self.sqlite_manager.delete_chunks_by_document(document_id)
                self.sqlite_manager.delete_search_index_by_document(document_id)
                self.chroma_manager.delete_document_chunks(document_id)
                self.logger.error("Parsing failed for %s: %s", file_info.file_path, parse_result.error_message)
                summary["errors"] += 1
                return {
                    "action": "parse_error",
                    "reason": parse_result.error_message or "parse_error",
                    "status": "error",
                    "document_id": document_id,
                }

            self.logger.info("Parsed successfully: %s", file_info.file_path)
            if len(parse_result.text.strip()) < 200:
                self.logger.warning("Very little text extracted: %s", file_info.file_path)
            if parse_result.metadata.get("is_garbled_text") == 1:
                score = parse_result.metadata.get("text_quality_score")
                self.logger.warning(
                    "Possible garbled PDF text detected (quality=%s): %s",
                    score,
                    file_info.file_path,
                )

            if self.content_filter is not None:
                filter_result = self.content_filter.evaluate(file_info.file_path, parse_result.text)
                if filter_result.should_skip:
                    document_id = self.sqlite_manager.mark_document_skipped(
                        file_path=str(file_info.file_path),
                        file_name=file_info.file_name,
                        extension=file_info.extension,
                        file_size=file_info.file_size,
                        modified_at=file_info.modified_at,
                        content_hash=content_hash,
                        parser_name=parse_result.parser_name,
                        skip_reason=filter_result.skip_reason or "content_filter",
                        index_fingerprint=self.index_fingerprint,
                    )
                    self.chroma_manager.delete_document_chunks(document_id)
                    self.logger.info(
                        "Skipping file after content filtering: %s | skip_reason=%s noise_score=%s metrics=%s",
                        file_info.file_path,
                        filter_result.skip_reason,
                        filter_result.noise_score,
                        filter_result.metrics,
                    )
                    summary["skipped"] += 1
                    summary["content_skipped"] += 1
                    return {
                        "action": "content_skipped",
                        "reason": filter_result.skip_reason or "content_filter",
                        "status": "skip",
                        "document_id": document_id,
                    }
                if filter_result.include_reason:
                    self.logger.info(
                        "Include rule applied: %s | include_reason=%s",
                        file_info.file_path,
                        filter_result.include_reason,
                    )

            cleaned_text = self.cleaner.clean(parse_result.text)
            chunks = self.chunker.chunk_text(cleaned_text)
            self.logger.info("Chunks created: %d", len(chunks))

            document_id = self.sqlite_manager.mark_document_indexing_started(
                file_path=str(file_info.file_path),
                file_name=file_info.file_name,
                extension=file_info.extension,
                file_size=file_info.file_size,
                modified_at=file_info.modified_at,
                content_hash=content_hash,
                parser_name=parse_result.parser_name,
                index_fingerprint=self.index_fingerprint,
                planned_action=item.action.value,
            )

            document_metadata = extract_document_metadata(
                document_id=document_id,
                file_name=file_info.file_name,
                cleaned_text=cleaned_text,
            )
            embeddings = self.embedding_service.encode_batch([chunk.text for chunk in chunks]) if chunks else []
            self.chroma_manager.delete_document_chunks(document_id)
            chunk_ids = self.sqlite_manager.replace_document_sqlite_index(
                document_id=document_id,
                file_path=str(file_info.file_path),
                file_name=file_info.file_name,
                extension=file_info.extension,
                file_size=file_info.file_size,
                modified_at=file_info.modified_at,
                content_hash=content_hash,
                parser_name=parse_result.parser_name,
                text_length=len(cleaned_text),
                chunks_count=len(chunks),
                chunks=chunks,
                metadata=document_metadata,
                full_text=cleaned_text,
                index_fingerprint=self.index_fingerprint,
            )
            self.logger.info("Saved document/chunks to SQLite: %s", file_info.file_path)

            if chunks:
                self.chroma_manager.add_chunks(
                    document_id=document_id,
                    file_metadata={
                        "file_path": str(file_info.file_path),
                        "file_name": file_info.file_name,
                        "extension": file_info.extension,
                    },
                    chunks=chunks,
                    embeddings=embeddings,
                    sqlite_chunk_ids=chunk_ids,
                )
                self.logger.info("Saved vectors to Chroma: %s", file_info.file_path)

            self.sqlite_manager.mark_document_index_complete(document_id, self.index_fingerprint)
            summary["indexed"] += 1
            return {
                "action": item.action.value,
                "reason": item.reason,
                "status": "indexed",
                "document_id": document_id,
            }
        except Exception as exc:  # pragma: no cover
            self.logger.error("Unhandled error while indexing %s: %s", file_info.file_path, exc)
            if document_id is not None:
                try:
                    self.sqlite_manager.mark_document_needs_repair(document_id, str(exc))
                except Exception as mark_exc:
                    self.logger.warning("Failed to mark document for repair %s: %s", document_id, mark_exc)
            summary["errors"] += 1
            return {
                "action": item.action.value,
                "reason": str(exc),
                "status": "error",
                "document_id": document_id,
            }

    def _log_progress(
        self,
        processed: int,
        total: int,
        summary: dict[str, int],
        started: float,
        progress_every: int,
    ) -> None:
        if total <= 0:
            return
        if processed % progress_every != 0 and processed != total:
            return

        elapsed_sec = max(perf_counter() - started, 1e-9)
        files_per_sec = processed / elapsed_sec
        remaining = max(total - processed, 0)
        eta_sec = remaining / files_per_sec if files_per_sec > 0 else 0.0
        self.logger.info(
            "Indexing progress | processed=%s/%s indexed=%s skipped=%s errors=%s speed=%.2f files/s eta=%.1fs",
            processed,
            total,
            summary["indexed"],
            summary["skipped"],
            summary["errors"],
            files_per_sec,
            eta_sec,
        )

    def _emit_progress(self, callback: ProgressCallback | None, payload: dict[str, object]) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except Exception as exc:  # pragma: no cover
            self.logger.warning("Indexing progress callback failed: %s", exc)

    @staticmethod
    def _empty_summary() -> dict[str, int]:
        return {
            "found": 0,
            "indexed": 0,
            "skipped": 0,
            "errors": 0,
            "deleted": 0,
            "new": 0,
            "modified": 0,
            "unchanged": 0,
            "repaired": 0,
            "config_changed": 0,
            "content_skipped": 0,
            "forced": 0,
        }

    @staticmethod
    def _increment_action_counter(summary: dict[str, int], action: IndexAction) -> None:
        mapping = {
            IndexAction.NEW: "new",
            IndexAction.MODIFIED: "modified",
            IndexAction.NEEDS_REPAIR: "repaired",
            IndexAction.CONFIG_CHANGED: "config_changed",
            IndexAction.FORCED: "forced",
        }
        key = mapping.get(action)
        if key is not None:
            summary[key] += 1

    @staticmethod
    def _processing_status(action: IndexAction) -> str:
        if action == IndexAction.NEEDS_REPAIR:
            return "repair"
        if action == IndexAction.CONFIG_CHANGED:
            return "config_changed"
        return "in_progress"
