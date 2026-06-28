"""Document search results panel."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ResultsWidget(QWidget):
    """Show aggregated document matches returned by RAG search."""

    HEADERS = ["Файл", "Путь", "Оценка", "Лучший фрагмент", "Фрагменты", "Действия"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.title_label = QLabel("Найдено документов: 0", self)
        self.table = QTableWidget(0, len(self.HEADERS), self)
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setWordWrap(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)

        layout = QVBoxLayout(self)
        layout.addWidget(self.title_label)
        layout.addWidget(self.table, 1)

    def set_documents(self, documents: list[object]) -> None:
        self.table.setRowCount(0)
        self.title_label.setText(f"Найдено документов: {len(documents)}")
        for row, document in enumerate(documents):
            self.table.insertRow(row)
            file_path = Path(str(self._value(document, "file_path", "")))
            best_chunk = self._value(document, "best_chunk", None)
            best_text = " ".join(str(self._value(best_chunk, "text", "")).split())
            matched_chunks = self._value(document, "matched_chunks", [])
            matched_chunks_count = self._value(document, "matched_chunks_count", len(matched_chunks))

            self._set_item(row, 0, str(self._value(document, "file_name", file_path.name)))
            self._set_item(row, 1, str(file_path))
            self._set_item(row, 2, f"{float(self._value(document, 'score', 0.0)):.4f}")
            self._set_item(row, 3, best_text)
            self._set_item(row, 4, str(matched_chunks_count))
            self.table.setCellWidget(row, 5, self._build_actions(file_path))
        self.table.resizeRowsToContents()

    @staticmethod
    def _value(item: object, key: str, default: object = None) -> object:
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    def _set_item(self, row: int, column: int, text: str) -> None:
        item = QTableWidgetItem(text)
        self.table.setItem(row, column, item)

    def _build_actions(self, file_path: Path) -> QWidget:
        container = QWidget(self)
        open_file = QPushButton("Файл", container)
        open_folder = QPushButton("Папка", container)
        open_file.setEnabled(file_path.exists())
        open_folder.setEnabled(file_path.parent.exists())
        open_file.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(file_path))))
        open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(file_path.parent))))

        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(open_file)
        layout.addWidget(open_folder)
        return container
