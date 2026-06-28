"""Indexed files page backed by the SQLite documents table."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import get_settings
from app.db.sqlite_manager import SQLiteManager
from app.ui.service_factories import SCHEMA_PATH
from app.ui.theme_manager import get_icon

STATUS_TOOLTIPS = {
    "pending": "Файл найден, но ещё не обработан",
    "in_progress": "Сейчас индексируется",
    "indexed": "Успешно проиндексирован",
    "checked_for_changes": "Проверяются хэш, время изменения и путь",
    "error": "Ошибка парсинга или индексации",
    "skip": "Пропущен: файл не изменился или отфильтрован по содержимому",
    "removed": "Файл отсутствует на диске или удалён из индекса",
    "repair": "Индекс документа восстанавливается",
    "config_changed": "Настройки индексации изменились, документ переиндексируется",
}


class IndexedFilesWidget(QWidget):
    """Show indexed documents as a directory tree with icon-only statuses."""

    reindex_requested = pyqtSignal(bool, bool)

    HEADERS = ["Файл", "Статус", "Размер", "Изменён", "Чанки", "Парсер", "Индексирован", "Путь"]
    SEARCH_DEBOUNCE_MS = 250
    PROGRESS_RENDER_DEBOUNCE_MS = 750
    LIVE_RENDER_DOCUMENT_LIMIT = 1500

    def __init__(self, *, theme: str = "dark", parent=None):
        super().__init__(parent)
        self.setObjectName("PageSurface")
        self._theme = theme
        self._active = False
        self._loaded_once = False
        self._refresh_pending = True
        self._documents_cache: list[dict[str, object]] = []
        self._document_map_by_path: dict[str, dict[str, object]] = {}
        self._live_status_by_path: dict[str, str] = {}
        self._prune_missing_on_next_refresh = False
        self._force_reindex = False
        self._last_summary = {"indexed": 0, "skipped": 0, "errors": 0}

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh)

        self._progress_render_timer = QTimer(self)
        self._progress_render_timer.setSingleShot(True)
        self._progress_render_timer.timeout.connect(self._render_cached_documents)

        self._filesystem_status_timer = QTimer(self)
        self._filesystem_status_timer.setInterval(3000)
        self._filesystem_status_timer.timeout.connect(self._render_cached_documents)

        title = QLabel("Индексированные файлы", self)
        title.setObjectName("pageTitle")
        subtitle = QLabel("Дерево документов из SQLite-индекса с текущими статусами обработки.", self)
        subtitle.setObjectName("pageSubtitle")

        self.refresh_button = QPushButton("Обновить", self)
        self.reindex_button = QPushButton("Индексировать", self)
        self.force_reindex_button = QPushButton("Переиндексировать всё", self)
        self.reindex_button.setObjectName("primaryButton")
        self.refresh_button.clicked.connect(self._manual_refresh)
        self.reindex_button.clicked.connect(lambda: self.reindex_requested.emit(False, False))
        self.force_reindex_button.clicked.connect(lambda: self.reindex_requested.emit(True, False))

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        actions.addWidget(self.refresh_button)
        actions.addWidget(self.reindex_button)
        actions.addWidget(self.force_reindex_button)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_col = QVBoxLayout()
        header_col.setContentsMargins(0, 0, 0, 0)
        header_col.setSpacing(4)
        header_col.addWidget(title)
        header_col.addWidget(subtitle)
        header_row.addLayout(header_col, 1)
        header_row.addLayout(actions)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("Поиск по имени, пути, расширению или статусу")
        self.search_input.textChanged.connect(lambda _text: self.schedule_refresh(self.SEARCH_DEBOUNCE_MS))

        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(len(self.HEADERS))
        self.tree.setHeaderLabels(self.HEADERS)
        self.tree.setIconSize(QSize(18, 18))
        self.tree.setAnimated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)

        panel = QFrame(self)
        panel.setObjectName("sectionPanel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(14, 14, 14, 14)
        panel_layout.setSpacing(12)
        panel_layout.addWidget(self.search_input)
        panel_layout.addWidget(self.tree, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        layout.addLayout(header_row)
        layout.addWidget(panel, 1)

    def set_active(self, active: bool) -> None:
        self._active = active
        if active:
            self._filesystem_status_timer.start()
        else:
            self._filesystem_status_timer.stop()
        if active and (not self._loaded_once or self._refresh_pending):
            self.schedule_refresh(0)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.refresh_icons()

    def refresh_icons(self) -> None:
        if self._loaded_once and self._active:
            self._render_cached_documents()

    def set_indexing_enabled(self, enabled: bool) -> None:
        self.reindex_button.setEnabled(enabled)
        self.force_reindex_button.setEnabled(enabled)

    def begin_indexing(self, *, force_reindex: bool) -> None:
        self._force_reindex = force_reindex
        self._live_status_by_path.clear()
        self._last_summary = {"indexed": 0, "skipped": 0, "errors": 0}
        self._refresh_pending = True
        if self._active:
            self._schedule_progress_render()

    def finish_indexing(self) -> None:
        self._live_status_by_path.clear()
        self._refresh_pending = True
        if self._active:
            self.schedule_refresh(350)

    def update_index_progress(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        phase = str(payload.get("phase", ""))
        file_path = str(payload.get("file_path", "") or "")
        summary = payload.get("summary", {})
        summary_dict = summary if isinstance(summary, dict) else {}

        if phase == "processing" and file_path:
            row = self._document_map_by_path.get(self._path_key(file_path))
            status = "in_progress" if self._force_reindex or row is None else "checked_for_changes"
            self._live_status_by_path[self._path_key(file_path)] = status
            self._schedule_progress_render()
            return

        if phase == "progress" and file_path:
            self._live_status_by_path[self._path_key(file_path)] = self._status_from_progress(
                file_path,
                summary_dict,
                payload,
            )
            self._last_summary = self._extract_summary(summary_dict)
            self._schedule_progress_render()
            return

        if phase == "finished":
            self.finish_indexing()

    def schedule_refresh(self, delay_ms: int = 0) -> None:
        self._refresh_pending = True
        if not self._active:
            return
        self._refresh_timer.start(max(0, delay_ms))

    def _manual_refresh(self) -> None:
        self._prune_missing_on_next_refresh = True
        self._live_status_by_path.clear()
        self.schedule_refresh(0)

    def refresh(self) -> None:
        if not self._active:
            self._refresh_pending = True
            return
        self._documents_cache = self._load_documents()
        if self._prune_missing_on_next_refresh:
            self._documents_cache = [
                row for row in self._documents_cache if Path(str(row.get("file_path", "") or "")).exists()
            ]
            self._prune_missing_on_next_refresh = False
        self._document_map_by_path = {
            self._path_key(str(row.get("file_path", "") or "")): row
            for row in self._documents_cache
            if row.get("file_path")
        }
        self._loaded_once = True
        self._refresh_pending = False
        self._render_cached_documents()

    def _schedule_progress_render(self) -> None:
        if not self._active or not self._loaded_once:
            return
        if len(self._documents_cache) > self.LIVE_RENDER_DOCUMENT_LIMIT:
            return
        self._progress_render_timer.start(self.PROGRESS_RENDER_DEBOUNCE_MS)

    def _render_cached_documents(self) -> None:
        if not self._active:
            return
        query = self.search_input.text().strip().casefold()
        documents = self._documents_cache
        if query:
            documents = [row for row in documents if query in self._search_blob(row)]
        self._render_tree(documents)

    def _render_tree(self, documents: list[dict[str, object]]) -> None:
        expanded_paths = self._expanded_directory_paths()
        self.tree.setUpdatesEnabled(False)
        try:
            self.tree.clear()
            if not documents:
                empty = QTreeWidgetItem(["Нет индексированных файлов", "", "", "", "", "", "", ""])
                self.tree.addTopLevelItem(empty)
                return

            directory_items: dict[str, QTreeWidgetItem] = {}
            folder_icon = get_icon("folder", self._theme)
            file_icon = get_icon("file", self._theme)
            directory_statuses: dict[str, list[str]] = {}
            row_statuses: list[tuple[dict[str, object], str]] = []

            for row in sorted(documents, key=lambda item: str(item.get("file_path", "")).casefold()):
                file_path = str(row.get("file_path", "") or "")
                if not file_path:
                    continue
                status = self._status_for_document(row)
                row_statuses.append((row, status))
                for ancestor in self._ancestor_directories(Path(file_path).parent):
                    directory_statuses.setdefault(self._path_key(str(ancestor)), []).append(status)

            for row, status in row_statuses:
                file_path = str(row.get("file_path", "") or "")
                parent_item = self._ensure_directory_items(Path(file_path).parent, directory_items, folder_icon)
                file_item = QTreeWidgetItem(
                    [
                        str(row.get("file_name", Path(file_path).name) or Path(file_path).name),
                        "",
                        self._format_size(row.get("file_size")),
                        self._format_modified(row.get("modified_at")),
                        str(row.get("chunks_count", 0) or 0),
                        str(row.get("parser_name", "") or ""),
                        str(row.get("last_indexed_at", "") or ""),
                        file_path,
                    ]
                )
                file_item.setIcon(0, file_icon)
                file_item.setIcon(1, get_icon(status, self._theme))
                file_item.setToolTip(0, file_path)
                file_item.setToolTip(1, STATUS_TOOLTIPS.get(status, status))
                file_item.setData(0, Qt.ItemDataRole.UserRole, file_path)
                parent_item.addChild(file_item)

            for key, item in directory_items.items():
                status = self._aggregate_folder_status(directory_statuses.get(key, []))
                item.setIcon(1, get_icon(status, self._theme))
                item.setToolTip(1, STATUS_TOOLTIPS.get(status, status))

            self._restore_expanded_directory_paths(expanded_paths)
            if not expanded_paths:
                self.tree.expandToDepth(1)
        finally:
            self.tree.setUpdatesEnabled(True)

    def _ensure_directory_items(
        self,
        directory: Path,
        directory_items: dict[str, QTreeWidgetItem],
        folder_icon,
    ) -> QTreeWidgetItem:
        parts = directory.parts or (str(directory),)
        parent_item: QTreeWidgetItem | None = None
        current_path: Path | None = None

        for part in parts:
            current_path = Path(part) if current_path is None else current_path / part
            key = self._path_key(str(current_path))
            item = directory_items.get(key)
            if item is None:
                item = QTreeWidgetItem([part, "", "", "", "", "", "", str(current_path)])
                item.setIcon(0, folder_icon)
                item.setToolTip(0, str(current_path))
                directory_items[key] = item
                if parent_item is None:
                    self.tree.addTopLevelItem(item)
                else:
                    parent_item.addChild(item)
            parent_item = item

        assert parent_item is not None
        return parent_item

    def _expanded_directory_paths(self) -> set[str]:
        expanded: set[str] = set()

        def collect(item: QTreeWidgetItem) -> None:
            path = str(item.data(0, Qt.ItemDataRole.UserRole) or item.text(7) or "")
            if path and item.childCount() > 0 and item.isExpanded():
                expanded.add(self._path_key(path))
            for index in range(item.childCount()):
                collect(item.child(index))

        for index in range(self.tree.topLevelItemCount()):
            collect(self.tree.topLevelItem(index))
        return expanded

    def _restore_expanded_directory_paths(self, expanded_paths: set[str]) -> None:
        if not expanded_paths:
            return

        def restore(item: QTreeWidgetItem) -> None:
            path = str(item.data(0, Qt.ItemDataRole.UserRole) or item.text(7) or "")
            if path and self._path_key(path) in expanded_paths:
                item.setExpanded(True)
            for index in range(item.childCount()):
                restore(item.child(index))

        for index in range(self.tree.topLevelItemCount()):
            restore(self.tree.topLevelItem(index))

    @staticmethod
    def _ancestor_directories(directory: Path) -> list[Path]:
        ancestors: list[Path] = []
        current: Path | None = directory
        while current is not None:
            ancestors.append(current)
            parent = current.parent
            if parent == current:
                break
            current = parent
        return ancestors

    @staticmethod
    def _aggregate_folder_status(statuses: list[str]) -> str:
        if not statuses:
            return "pending"
        if all(status == "indexed" for status in statuses):
            return "indexed"
        priority = (
            "error",
            "repair",
            "in_progress",
            "removed",
            "config_changed",
            "pending",
            "checked_for_changes",
            "skip",
            "indexed",
        )
        for status in priority:
            if status in statuses:
                return status
        return statuses[0]

    def _status_from_progress(
        self,
        file_path: str,
        summary: dict[object, object],
        payload: dict[str, object] | None = None,
    ) -> str:
        if payload is not None:
            status = str(payload.get("status", "") or "")
            if status:
                return status
        current_summary = self._extract_summary(summary)
        if current_summary["errors"] > self._last_summary["errors"]:
            return "error"
        if current_summary["skipped"] > self._last_summary["skipped"]:
            return "skip"
        if current_summary["indexed"] > self._last_summary["indexed"]:
            return "indexed"
        row = self._document_map_by_path.get(self._path_key(file_path))
        return self._status_for_document(row) if row is not None else "pending"

    def _status_for_document(self, row: dict[str, object] | None) -> str:
        if row is None:
            return "pending"
        file_path = str(row.get("file_path", "") or "")
        live_status = self._live_status_by_path.get(self._path_key(file_path))
        if live_status:
            return live_status
        if file_path and not Path(file_path).exists():
            return "removed"
        index_status = str(row.get("index_status", "") or "").casefold()
        parse_status = str(row.get("parse_status", "") or "").casefold()
        try:
            needs_repair = int(row.get("needs_repair") or 0)
        except (TypeError, ValueError):
            needs_repair = 0

        if needs_repair == 1 or index_status == "indexing":
            return "repair"
        if index_status == "skipped" or parse_status == "skipped":
            return "skip"
        if parse_status == "error" or index_status == "error" or row.get("error_message"):
            return "error"
        if parse_status == "success" and index_status in ("", "indexed"):
            return "indexed"
        return "pending"

    def _load_documents(self) -> list[dict[str, object]]:
        try:
            settings = get_settings()
            manager = SQLiteManager(settings.sqlite_db_path, SCHEMA_PATH)
            manager.init_schema()
            return manager.list_documents()
        except Exception:
            return []

    def _search_blob(self, row: dict[str, object]) -> str:
        status = self._status_for_document(row)
        return " ".join(
            [
                str(row.get("file_name", "")),
                str(row.get("file_path", "")),
                str(row.get("extension", "")),
                str(row.get("parser_name", "")),
                status,
            ]
        ).casefold()

    @staticmethod
    def _extract_summary(summary: dict[object, object]) -> dict[str, int]:
        result = {"indexed": 0, "skipped": 0, "errors": 0}
        for key in result:
            try:
                result[key] = int(summary.get(key, 0) or 0)
            except (TypeError, ValueError):
                result[key] = 0
        return result

    @staticmethod
    def _format_size(value: object) -> str:
        try:
            size = int(value)
        except (TypeError, ValueError):
            return ""
        units = ("B", "KB", "MB", "GB")
        amount = float(size)
        unit = units[0]
        for unit in units:
            if amount < 1024 or unit == units[-1]:
                break
            amount /= 1024
        return f"{amount:.1f} {unit}" if unit != "B" else f"{size} B"

    @staticmethod
    def _format_modified(value: object) -> str:
        try:
            timestamp = float(value)
        except (TypeError, ValueError):
            return ""
        try:
            return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError):
            return ""

    @staticmethod
    def _path_key(path: str) -> str:
        return str(Path(path)).casefold()
