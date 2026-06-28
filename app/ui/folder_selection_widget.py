"""Folder selection page backed by the existing checkable directory tree."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.ui.directory_tree_widget import DirectoryTreeWidget
from app.ui.user_settings import IndexRoot, UserSettingsStore


class FolderSelectionWidget(QWidget):
    """Editor for indexing roots and user exclusion filters."""

    settings_changed = pyqtSignal(object)

    def __init__(self, settings_store: UserSettingsStore, parent=None):
        super().__init__(parent)
        self.setObjectName("PageSurface")
        self.store = settings_store
        self._syncing = False

        title = QLabel("Выбор папок для индексации", self)
        title.setObjectName("pageTitle")
        subtitle = QLabel("Отметьте директории в дереве и настройте пользовательские исключения.", self)
        subtitle.setObjectName("pageSubtitle")

        header_layout = QVBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)

        self.directory_tree = DirectoryTreeWidget(parent=self)
        self.directory_tree.directory_checked.connect(self._on_tree_directory_checked)

        tree_panel = QFrame(self)
        tree_panel.setObjectName("sectionPanel")
        tree_layout = QVBoxLayout(tree_panel)
        tree_layout.setContentsMargins(14, 14, 14, 14)
        tree_layout.setSpacing(10)
        tree_label = QLabel("Дерево директорий", tree_panel)
        tree_label.setObjectName("mutedLabel")
        tree_layout.addWidget(tree_label)
        tree_layout.addWidget(self.directory_tree, 1)

        self.roots_list = QListWidget(self)
        self.roots_list.itemChanged.connect(self._on_root_item_changed)
        self.remove_root_button = QPushButton("Удалить выбранный корень", self)
        self.remove_root_button.clicked.connect(self._remove_selected_root)

        self.excluded_dirs_edit = self._build_filter_edit("Имя папки, маска или полный путь")
        self.excluded_globs_edit = self._build_filter_edit("Маска имени или пути, например *.log или */generated/*.txt")
        self.excluded_path_keywords_edit = self._build_filter_edit("Фрагмент полного пути")
        self.excluded_file_name_keywords_edit = self._build_filter_edit("Фрагмент имени файла")
        for edit in (
            self.excluded_dirs_edit,
            self.excluded_globs_edit,
            self.excluded_path_keywords_edit,
            self.excluded_file_name_keywords_edit,
        ):
            edit.textChanged.connect(self._on_filters_changed)

        side_panel = QFrame(self)
        side_panel.setObjectName("sectionPanel")
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(14, 14, 14, 14)
        side_layout.setSpacing(10)
        roots_label = QLabel("Выбранные корни индексации", side_panel)
        roots_label.setObjectName("mutedLabel")
        side_layout.addWidget(roots_label)
        side_layout.addWidget(self.roots_list, 1)
        side_layout.addWidget(self.remove_root_button)
        side_layout.addSpacing(8)
        self._add_filter(side_layout, "Исключённые папки", self.excluded_dirs_edit)
        self._add_filter(side_layout, "Исключённые шаблоны файлов", self.excluded_globs_edit)
        self._add_filter(side_layout, "Исключённые слова в пути", self.excluded_path_keywords_edit)
        self._add_filter(side_layout, "Исключённые слова в имени файла", self.excluded_file_name_keywords_edit)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(tree_panel)
        splitter.addWidget(side_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        layout.addLayout(header_layout)
        layout.addWidget(splitter, 1)

        self.refresh_from_store()

    def refresh_from_store(self) -> None:
        self._syncing = True
        try:
            settings = self.store.settings
            self.roots_list.blockSignals(True)
            self.roots_list.clear()
            for root in settings.index_roots:
                item = QListWidgetItem(root.path)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if root.enabled else Qt.CheckState.Unchecked)
                self.roots_list.addItem(item)
            self.roots_list.blockSignals(False)

            checked_paths = {root.path for root in settings.index_roots if root.enabled}
            self.directory_tree.set_checked_paths(checked_paths)
            self.excluded_dirs_edit.setPlainText("\n".join(settings.filters.excluded_dirs))
            self.excluded_globs_edit.setPlainText("\n".join(settings.filters.excluded_globs))
            self.excluded_path_keywords_edit.setPlainText("\n".join(settings.filters.excluded_path_keywords))
            self.excluded_file_name_keywords_edit.setPlainText(
                "\n".join(settings.filters.excluded_file_name_keywords)
            )
        finally:
            self._syncing = False

    def enabled_roots(self) -> list[Path]:
        return [Path(root.path) for root in self.store.settings.index_roots if root.enabled]

    def _build_filter_edit(self, placeholder: str) -> QPlainTextEdit:
        edit = QPlainTextEdit(self)
        edit.setPlaceholderText(f"{placeholder}\nОдин шаблон на строку")
        edit.setMaximumBlockCount(1000)
        edit.setFixedHeight(70)
        return edit

    def _add_filter(self, layout: QVBoxLayout, label: str, edit: QPlainTextEdit) -> None:
        label_widget = QLabel(label, self)
        label_widget.setObjectName("mutedLabel")
        layout.addWidget(label_widget)
        layout.addWidget(edit)

    def _remove_selected_root(self) -> None:
        current = self.roots_list.currentItem()
        if current is None:
            return
        key = self._path_key(current.text())
        self.store.settings.index_roots = [
            root for root in self.store.settings.index_roots if self._path_key(root.path) != key
        ]
        self._save_and_refresh()

    def _on_root_item_changed(self, item: QListWidgetItem) -> None:
        if self._syncing:
            return
        key = self._path_key(item.text())
        for root in self.store.settings.index_roots:
            if self._path_key(root.path) == key:
                root.enabled = item.checkState() == Qt.CheckState.Checked
                break
        self._save_and_refresh()

    def _on_tree_directory_checked(self, path: str, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            self._add_or_enable_root(path)
            return

        key = self._path_key(path)
        for root in self.store.settings.index_roots:
            if self._path_key(root.path) == key:
                root.enabled = False
                break
        self._save_and_refresh()

    def _add_or_enable_root(self, path: str) -> None:
        normalized = str(Path(path))
        key = self._path_key(normalized)
        for root in self.store.settings.index_roots:
            if self._path_key(root.path) == key:
                root.enabled = True
                self._save_and_refresh()
                return

        self.store.settings.index_roots.append(IndexRoot(path=normalized, enabled=True))
        self._save_and_refresh()

    def _on_filters_changed(self) -> None:
        if self._syncing:
            return
        filters = self.store.settings.filters
        filters.excluded_dirs = self._lines(self.excluded_dirs_edit)
        filters.excluded_globs = self._lines(self.excluded_globs_edit)
        filters.excluded_path_keywords = self._lines(self.excluded_path_keywords_edit)
        filters.excluded_file_name_keywords = self._lines(self.excluded_file_name_keywords_edit)
        self._save_and_emit()

    def _save_and_refresh(self) -> None:
        self.store.save()
        self.refresh_from_store()
        self.settings_changed.emit(self.store.settings)

    def _save_and_emit(self) -> None:
        self.store.save()
        self.settings_changed.emit(self.store.settings)

    @staticmethod
    def _lines(edit: QPlainTextEdit) -> list[str]:
        lines: list[str] = []
        seen: set[str] = set()
        for line in edit.toPlainText().splitlines():
            text = line.strip()
            if not text or text in seen:
                continue
            lines.append(text)
            seen.add(text)
        return lines

    @staticmethod
    def _path_key(path: str) -> str:
        return str(Path(path)).casefold()
