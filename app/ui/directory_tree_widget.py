"""Lazy directory tree with checkbox selection."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QDir, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QFileSystemModel
from PyQt6.QtWidgets import QTreeView, QVBoxLayout, QWidget


class CheckableFileSystemModel(QFileSystemModel):
    """QFileSystemModel variant that stores checked directory paths."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._checked_paths: set[str] = set()

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)):
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0:
            path = self.filePath(index)
            return Qt.CheckState.Checked if path in self._checked_paths else Qt.CheckState.Unchecked
        return super().data(index, role)

    def flags(self, index: QModelIndex):
        flags = super().flags(index)
        if index.isValid() and index.column() == 0 and self.isDir(index):
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(self, index: QModelIndex, value, role: int = int(Qt.ItemDataRole.EditRole)) -> bool:
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0 and self.isDir(index):
            path = self.filePath(index)
            if value == Qt.CheckState.Checked.value or value == Qt.CheckState.Checked:
                self._checked_paths.add(path)
            else:
                self._checked_paths.discard(path)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.CheckStateRole])
            return True
        return super().setData(index, value, role)

    def set_checked_paths(self, paths: set[str]) -> None:
        self._checked_paths = set(paths)
        self.layoutChanged.emit()


class DirectoryTreeWidget(QWidget):
    """Directory-only tree that uses QFileSystemModel lazy loading."""

    directory_checked = pyqtSignal(str, bool)

    def __init__(self, root_path: str | Path | None = None, parent=None):
        super().__init__(parent)
        self.model = CheckableFileSystemModel(self)
        self.model.setFilter(QDir.Filter.AllDirs | QDir.Filter.NoDotAndDotDot | QDir.Filter.Drives)
        self.model.setResolveSymlinks(False)

        self.tree = QTreeView(self)
        self.tree.setModel(self.model)
        self.tree.setHeaderHidden(True)
        self.tree.setAnimated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        for column in range(1, 4):
            self.tree.hideColumn(column)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree)

        self.model.dataChanged.connect(self._on_data_changed)
        self.set_root_path(root_path if root_path is not None else QDir.rootPath())

    def set_root_path(self, root_path: str | Path) -> None:
        path = str(Path(root_path))
        index = self.model.setRootPath(path)
        self.tree.setRootIndex(index)

    def set_checked_paths(self, paths: set[str]) -> None:
        self.model.set_checked_paths(paths)

    def _on_data_changed(self, top_left: QModelIndex, _bottom_right: QModelIndex, roles: list[int]) -> None:
        if Qt.ItemDataRole.CheckStateRole not in roles:
            return
        path = self.model.filePath(top_left)
        checked = self.model.data(top_left, Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
        self.directory_checked.emit(path, checked)
