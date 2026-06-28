"""Developer diagnostics viewer."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from PyQt6.QtCore import QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)


class LogsWidget(QWidget):
    """Show developer diagnostics: metric notes and live logs."""

    def __init__(self, log_path: Path = Path("data/logs/indexer.log"), parent=None):
        super().__init__(parent)
        self.setObjectName("PageSurface")
        self.log_path = log_path

        explanation_group = QGroupBox("Как читать результаты поиска", self)
        explanation_layout = QVBoxLayout(explanation_group)
        explanation = QLabel(
            "Оценка показывает итоговую релевантность документа после агрегации найденных фрагментов. "
            "Чем выше оценка, тем сильнее документ похож на запрос.\n\n"
            "Лучший фрагмент - самый релевантный фрагмент документа. Именно он обычно лучше всего объясняет, "
            "почему документ попал в выдачу.\n\n"
            "Количество найденных фрагментов показывает, сколько частей документа попали в поиск. "
            "Большое число не всегда означает лучший ответ: итоговая оценка сильнее зависит от качества верхних фрагментов.\n\n"
            "Фрагменты контекста - сколько фрагментов реально отправлено в языковую модель после отбора и ограничения контекста.",
            self,
        )
        explanation.setWordWrap(True)
        explanation_layout.addWidget(explanation)

        self.level_combo = QComboBox(self)
        self.level_combo.addItems(["Все", "INFO", "WARNING", "ERROR"])
        self.level_combo.currentTextChanged.connect(self.refresh)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("Поиск в логах")
        self.search_input.textChanged.connect(self.refresh)

        self.open_button = QPushButton("Открыть файл", self)
        self.open_button.clicked.connect(self._open_log_file)

        controls = QHBoxLayout()
        controls.addWidget(self.level_combo)
        controls.addWidget(self.search_input, 1)
        controls.addWidget(self.open_button)

        self.viewer = QPlainTextEdit(self)
        self.viewer.setObjectName("logViewer")
        self.viewer.setReadOnly(True)
        self.viewer.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        layout = QVBoxLayout(self)
        layout.addWidget(explanation_group)
        layout.addLayout(controls)
        layout.addWidget(self.viewer, 1)

        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def refresh(self) -> None:
        lines = self._tail_lines(600)
        level = self.level_combo.currentText()
        query = self.search_input.text().strip().casefold()
        filtered: list[str] = []
        for line in lines:
            if level != "Все" and f"| {level} |" not in line:
                continue
            if query and query not in line.casefold():
                continue
            filtered.append(line)
        self.viewer.setPlainText("\n".join(filtered))
        self.viewer.verticalScrollBar().setValue(self.viewer.verticalScrollBar().maximum())

    def _tail_lines(self, max_lines: int) -> list[str]:
        if not self.log_path.exists():
            return []
        try:
            with self.log_path.open("r", encoding="utf-8", errors="replace") as file:
                return list(deque((line.rstrip("\n") for line in file), maxlen=max_lines))
        except OSError as exc:
            return [f"ERROR | Не удалось прочитать лог: {exc}"]

    def _open_log_file(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.write_text("", encoding="utf-8")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.log_path.resolve())))
