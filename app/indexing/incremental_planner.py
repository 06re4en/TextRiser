from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
import logging

from app.models import FileInfo
from app.utils.file_hash import compute_sha256


class IndexAction(StrEnum):
    NEW = "new"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"
    DELETED = "deleted"
    NEEDS_REPAIR = "needs_repair"
    CONFIG_CHANGED = "config_changed"
    FORCED = "forced"


@dataclass(slots=True)
class IndexPlanItem:
    action: IndexAction
    reason: str
    file_info: FileInfo | None = None
    stored_document: dict[str, object] | None = None
    current_hash: str | None = None


@dataclass(slots=True)
class IndexPlan:
    items: list[IndexPlanItem]

    @property
    def files_to_process(self) -> list[IndexPlanItem]:
        return [
            item
            for item in self.items
            if item.action
            in {
                IndexAction.NEW,
                IndexAction.MODIFIED,
                IndexAction.NEEDS_REPAIR,
                IndexAction.CONFIG_CHANGED,
                IndexAction.FORCED,
            }
        ]

    @property
    def deleted_items(self) -> list[IndexPlanItem]:
        return [item for item in self.items if item.action == IndexAction.DELETED]

    @property
    def unchanged_items(self) -> list[IndexPlanItem]:
        return [item for item in self.items if item.action == IndexAction.UNCHANGED]


class IncrementalIndexPlanner:
    def __init__(
        self,
        *,
        sqlite_manager,
        chroma_manager,
        index_fingerprint: str,
        logger: logging.Logger,
        use_fast_mtime_check: bool = True,
    ):
        self.sqlite_manager = sqlite_manager
        self.chroma_manager = chroma_manager
        self.index_fingerprint = index_fingerprint
        self.logger = logger
        self.use_fast_mtime_check = use_fast_mtime_check

    def build_plan(
        self,
        *,
        roots: list[Path],
        files: list[FileInfo],
        force_reindex: bool = False,
    ) -> IndexPlan:
        normalized_roots = [self._normalize_path(root) for root in roots]
        scanned_by_path = {self._normalize_path(file_info.file_path): file_info for file_info in files}
        stored_by_path = {
            self._normalize_path(str(document["file_path"])): document
            for document in self.sqlite_manager.list_documents()
            if document.get("file_path")
        }

        items: list[IndexPlanItem] = []

        for stored_path, stored_document in stored_by_path.items():
            if not self._is_under_any_root(Path(stored_path), normalized_roots):
                continue
            if stored_path in scanned_by_path:
                continue
            items.append(
                IndexPlanItem(
                    action=IndexAction.DELETED,
                    reason="not_found_in_scan",
                    stored_document=stored_document,
                )
            )

        for file_info in files:
            normalized_path = self._normalize_path(file_info.file_path)
            stored_document = stored_by_path.get(normalized_path)

            if stored_document is None:
                items.append(
                    IndexPlanItem(
                        action=IndexAction.NEW,
                        reason="not_in_sqlite",
                        file_info=file_info,
                    )
                )
                continue

            if force_reindex:
                items.append(
                    IndexPlanItem(
                        action=IndexAction.FORCED,
                        reason="force_reindex",
                        file_info=file_info,
                        stored_document=stored_document,
                    )
                )
                continue

            repair_reason = self._repair_reason(stored_document)
            if repair_reason is not None:
                items.append(
                    IndexPlanItem(
                        action=IndexAction.NEEDS_REPAIR,
                        reason=repair_reason,
                        file_info=file_info,
                        stored_document=stored_document,
                    )
                )
                continue

            stored_fingerprint = str(stored_document.get("index_fingerprint") or "")
            if stored_fingerprint != self.index_fingerprint:
                items.append(
                    IndexPlanItem(
                        action=IndexAction.CONFIG_CHANGED,
                        reason="index_fingerprint_changed",
                        file_info=file_info,
                        stored_document=stored_document,
                    )
                )
                continue

            if self._mtime_size_unchanged(stored_document, file_info):
                items.append(
                    IndexPlanItem(
                        action=IndexAction.UNCHANGED,
                        reason="mtime_size_unchanged",
                        file_info=file_info,
                        stored_document=stored_document,
                    )
                )
                continue

            current_hash = compute_sha256(file_info.file_path)
            if str(stored_document.get("content_hash") or "") == current_hash:
                items.append(
                    IndexPlanItem(
                        action=IndexAction.UNCHANGED,
                        reason="hash_unchanged",
                        file_info=file_info,
                        stored_document=stored_document,
                        current_hash=current_hash,
                    )
                )
                continue

            items.append(
                IndexPlanItem(
                    action=IndexAction.MODIFIED,
                    reason="content_hash_changed",
                    file_info=file_info,
                    stored_document=stored_document,
                    current_hash=current_hash,
                )
            )

        return IndexPlan(items)

    def _repair_reason(self, stored_document: dict[str, object]) -> str | None:
        document_id = int(stored_document["document_id"])
        if int(stored_document.get("needs_repair") or 0) == 1:
            return "marked_needs_repair"

        if str(stored_document.get("parse_status") or "").casefold() != "success":
            return None

        expected_chunks = int(stored_document.get("chunks_count") or 0)
        actual_chunks = self.sqlite_manager.count_chunks_by_document_id(document_id)
        if actual_chunks != expected_chunks:
            return "chunks_count_mismatch"

        if not self.sqlite_manager.sqlite_index_complete(document_id):
            return "sqlite_index_incomplete"

        if not self.chroma_manager.document_chunks_exist(document_id, expected_chunks):
            return "chroma_count_mismatch"

        return None

    def _mtime_size_unchanged(self, stored_document: dict[str, object], file_info: FileInfo) -> bool:
        if not self.use_fast_mtime_check:
            return False
        try:
            stored_file_size = int(stored_document.get("file_size") or -1)
            stored_mtime = float(stored_document.get("modified_at") or -1.0)
        except (TypeError, ValueError):
            return False
        return stored_file_size == file_info.file_size and abs(stored_mtime - file_info.modified_at) < 0.001

    @staticmethod
    def _normalize_path(path: str | Path) -> str:
        try:
            return str(Path(path).resolve())
        except OSError:
            return str(Path(path))

    @staticmethod
    def _is_under_any_root(path: Path, roots: list[str]) -> bool:
        for root in roots:
            try:
                path.relative_to(Path(root))
                return True
            except ValueError:
                continue
        return False
