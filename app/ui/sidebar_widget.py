"""Vertical navigation sidebar for the desktop UI."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QPushButton, QVBoxLayout

from app.ui.theme_manager import get_icon

SIDEBAR_WIDTH = 76
BUTTON_SIZE = 48
ICON_SIZE = 24


class SidebarWidget(QFrame):
    """Compact left navigation rail with themed icons."""

    page_requested = pyqtSignal(str)

    def __init__(self, *, theme: str = "dark", developer_mode: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("SidebarWidget")
        self.setFixedWidth(SIDEBAR_WIDTH)
        self._theme = theme
        self._developer_mode = developer_mode
        self._active_page = "chat"
        self._text_scale = 1.0
        self._buttons: dict[str, QPushButton] = {}

        self._layout = QVBoxLayout(self)
        self._sync_metrics()
        self._build()

    def _build(self) -> None:
        self._add_button("chat", "chat", "Чат")
        self._layout.addSpacing(self._scaled(18))
        self._add_button("indexed", "indexed_files", "Индексированные файлы")
        self._add_button("folders", "folder", "Выбор папок")
        self._add_button("settings", "settings", "Настройки")
        if self._developer_mode:
            self._add_button("logs", "dev", "Логи разработчика")
        self._layout.addStretch(1)
        self._sync_active_state()

    def _add_button(self, page_key: str, icon_name: str, tooltip: str) -> None:
        button = QPushButton(self)
        button.setObjectName("sidebarButton")
        button.setProperty("page", page_key)
        button.setProperty("iconName", icon_name)
        button.setProperty("active", "false")
        button.setToolTip(tooltip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button_size = self._scaled(BUTTON_SIZE)
        icon_size = self._scaled(ICON_SIZE)
        button.setFixedSize(button_size, button_size)
        button.setIconSize(QSize(icon_size, icon_size))
        button.setIcon(get_icon(icon_name, self._theme))
        button.clicked.connect(lambda _checked=False, key=page_key: self.page_requested.emit(key))
        self._buttons[page_key] = button
        self._layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)

    def set_active_page(self, page_key: str) -> None:
        if page_key == self._active_page:
            return
        self._active_page = page_key
        self._sync_active_state()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.refresh_icons()

    def set_text_scale(self, text_scale: float) -> None:
        next_scale = max(0.85, min(1.35, float(text_scale)))
        if abs(next_scale - self._text_scale) < 0.001:
            return
        self._text_scale = next_scale
        self._sync_metrics()
        self._rebuild()

    def set_developer_mode(self, enabled: bool) -> None:
        if enabled == self._developer_mode:
            return
        self._developer_mode = enabled
        self._rebuild()

    def refresh_icons(self) -> None:
        for button in self._buttons.values():
            icon_name = str(button.property("iconName") or "")
            button.setIcon(get_icon(icon_name, self._theme))

    def _rebuild(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._buttons.clear()
        self._sync_metrics()
        self._build()

    def _sync_active_state(self) -> None:
        for key, button in self._buttons.items():
            button.setProperty("active", "true" if key == self._active_page else "false")
            button.style().unpolish(button)
            button.style().polish(button)

    def _sync_metrics(self) -> None:
        self.setFixedWidth(self._scaled(SIDEBAR_WIDTH))
        self._layout.setContentsMargins(
            self._scaled(14),
            self._scaled(16),
            self._scaled(14),
            self._scaled(16),
        )
        self._layout.setSpacing(self._scaled(10))

    def _scaled(self, value: int) -> int:
        return max(1, round(value * self._text_scale))
