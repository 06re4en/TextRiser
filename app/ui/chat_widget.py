"""Chat panel for query input, streamed answers, and source attachments."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from math import ceil

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.ui.theme_manager import get_icon

DEFAULT_ACCENT_COLOR = "#2563eb"
CONTENT_MAX_WIDTH = 1180


def _valid_color(color: str) -> str:
    parsed = QColor(str(color).strip())
    return parsed.name() if parsed.isValid() else DEFAULT_ACCENT_COLOR


def _mix(color: str, target: str, ratio: float) -> str:
    source_color = QColor(_valid_color(color))
    target_color = QColor(target)
    ratio = max(0.0, min(1.0, ratio))
    red = round(source_color.red() * (1 - ratio) + target_color.red() * ratio)
    green = round(source_color.green() * (1 - ratio) + target_color.green() * ratio)
    blue = round(source_color.blue() * (1 - ratio) + target_color.blue() * ratio)
    return QColor(red, green, blue).name()


def _text_for_background(color: str) -> str:
    parsed = QColor(_valid_color(color))
    luminance = (0.299 * parsed.red() + 0.587 * parsed.green() + 0.114 * parsed.blue()) / 255
    return "#111827" if luminance > 0.62 else "#ffffff"


class FileAttachmentWidget(QFrame):
    """Clickable file attachment card used inside assistant messages."""

    def __init__(self, file_path: str, *, theme: str = "dark", parent=None):
        super().__init__(parent)
        self.file_path = os.path.normpath(file_path)
        self.file_name = os.path.basename(self.file_path) or self.file_path
        self._theme = theme
        self._text_scale = 1.0

        self.setObjectName("FileAttachment")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(self.file_path)

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(12, 8, 12, 8)
        self._layout.setSpacing(10)

        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(24, 24)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self.icon_label)

        self.name_label = QLabel(self.file_name, self)
        self.name_label.setObjectName("FileAttachmentName")
        self.name_label.setWordWrap(True)
        self._layout.addWidget(self.name_label)

        self._layout.addStretch(1)

        self.explorer_button = QPushButton(self)
        self.explorer_button.setObjectName("FileExplorerButton")
        self.explorer_button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.explorer_button.setIconSize(QSize(18, 18))
        self.explorer_button.setFixedSize(28, 28)
        self.explorer_button.setToolTip("Показать в папке")
        self.explorer_button.clicked.connect(self.open_in_explorer)
        self._layout.addWidget(self.explorer_button)
        self._sync_icons()

    def set_text_scale(self, text_scale: float) -> None:
        self._text_scale = max(0.85, min(1.35, float(text_scale)))
        scale = self._text_scale
        self._layout.setContentsMargins(
            max(1, round(12 * scale)),
            max(1, round(8 * scale)),
            max(1, round(12 * scale)),
            max(1, round(8 * scale)),
        )
        self._layout.setSpacing(max(1, round(10 * scale)))
        icon_size = max(16, round(24 * scale))
        self.icon_label.setFixedSize(icon_size, icon_size)
        button_size = max(22, round(28 * scale))
        explorer_icon_size = max(14, round(18 * scale))
        self.explorer_button.setIconSize(QSize(explorer_icon_size, explorer_icon_size))
        self.explorer_button.setFixedSize(button_size, button_size)
        self._sync_icons()

    def set_theme(self, theme: str) -> None:
        self._theme = str(theme).strip().lower()
        self._sync_icons()

    def _sync_icons(self) -> None:
        pixmap_size = max(14, round(20 * self._text_scale))
        self.icon_label.setPixmap(get_icon("file", self._theme).pixmap(pixmap_size, pixmap_size))
        self.explorer_button.setIcon(get_icon("folder", self._theme))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.open_file()
            event.accept()
            return
        super().mousePressEvent(event)

    def open_file(self) -> None:
        if not os.path.exists(self.file_path):
            return

        if sys.platform.startswith("win"):
            os.startfile(self.file_path)  # type: ignore[attr-defined]
        elif sys.platform.startswith("darwin"):
            subprocess.Popen(["open", self.file_path])
        else:
            subprocess.Popen(["xdg-open", self.file_path])

    def open_in_explorer(self) -> None:
        if not os.path.exists(self.file_path):
            return

        file_path = os.path.normpath(self.file_path)
        if sys.platform.startswith("win"):
            subprocess.Popen(f'explorer.exe /select,"{file_path}"')
        elif sys.platform.startswith("darwin"):
            subprocess.Popen(["open", "-R", file_path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(file_path)])


class MessageText(QTextBrowser):
    """Read-only bubble text with reliable word wrapping and auto height."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.setObjectName("bubbleText")
        self.setReadOnly(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.document().setDocumentMargin(0)
        self.set_message_text(text)

    def set_message_text(self, text: str) -> None:
        self.setPlainText(text if text else "...")
        self._sync_height()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_height()

    def _sync_height(self) -> None:
        width = max(1, self.viewport().width())
        self.document().setTextWidth(width)
        height = max(22, ceil(self.document().size().height()) + 2)
        if self.height() != height:
            self.setFixedHeight(height)
            self.updateGeometry()


class ChatWidget(QWidget):
    """Chat-like user query input and generated answer output."""

    query_submitted = pyqtSignal(str)

    def __init__(self, parent=None, accent_color: str = DEFAULT_ACCENT_COLOR, theme: str = "dark"):
        super().__init__(parent)
        self.setObjectName("PageSurface")
        self._messages: list[dict[str, object]] = []
        self._accent_color = DEFAULT_ACCENT_COLOR
        self._theme = theme
        self._text_scale = 1.0

        self.header_label = QLabel("TextRiser", self)
        self.header_label.setObjectName("chatHeaderLabel")

        self.status_label = QLabel("Готово", self)
        self.status_label.setObjectName("chatStatusLabel")
        self.status_label.setProperty("state", "normal")

        self.header_layout = QHBoxLayout()
        self.header_layout.addWidget(self.header_label)
        self.header_layout.addStretch(1)
        self.header_layout.addWidget(self.status_label)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setObjectName("conversationArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.scroll_content = QWidget(self.scroll_area)
        self.scroll_content.setObjectName("conversationContent")
        self.messages_layout = QVBoxLayout(self.scroll_content)
        self.messages_layout.setContentsMargins(16, 18, 16, 18)
        self.messages_layout.setSpacing(14)

        self.empty_state = self._build_empty_state()
        self.messages_layout.addWidget(self.empty_state)
        self.messages_layout.addStretch(1)
        self.scroll_area.setWidget(self.scroll_content)

        self.query_input = QLineEdit(self)
        self.query_input.setObjectName("chatInput")
        self.query_input.setPlaceholderText("Спросите по индексированным документам")
        self.query_input.returnPressed.connect(self._submit_query)

        self.send_button = QPushButton("↑", self)
        self.send_button.setObjectName("chatSendButton")
        self.send_button.setFixedSize(36, 36)
        self.send_button.setToolTip("Отправить")
        self.send_button.clicked.connect(self._submit_query)

        self.input_frame = QFrame(self)
        self.input_frame.setObjectName("chatInputFrame")
        self.input_frame.setMaximumWidth(CONTENT_MAX_WIDTH)
        self.input_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.input_layout = QHBoxLayout(self.input_frame)
        self.input_layout.setContentsMargins(10, 8, 8, 8)
        self.input_layout.addWidget(self.query_input, 1)
        self.input_layout.addWidget(self.send_button)

        self.input_row = QHBoxLayout()
        self.input_row.setContentsMargins(0, 0, 0, 0)
        self.input_row.addStretch(1)
        self.input_row.addWidget(self.input_frame, 1)
        self.input_row.addStretch(1)

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(20, 16, 20, 16)
        self.main_layout.setSpacing(10)
        self.main_layout.addLayout(self.header_layout)
        self.main_layout.addWidget(self.scroll_area, 1)
        self.main_layout.addLayout(self.input_row)
        self.set_text_scale(1.0)
        self.set_accent_color(accent_color)

    def set_busy(self, busy: bool) -> None:
        self.query_input.setEnabled(not busy)
        self.send_button.setEnabled(not busy)

    def start_exchange(self, query: str) -> None:
        self._hide_empty_state()
        self._add_message("user", query)
        self._add_message("assistant", "")
        self.query_input.clear()
        self.set_status("Поиск документов", "normal")
        self._scroll_to_bottom()

    def reset_answer(self) -> None:
        self._ensure_assistant_message()
        self._set_current_text("")
        self._set_current_documents([])
        self.set_status("Поиск документов", "normal")

    def set_answer(self, answer: str) -> None:
        self._ensure_assistant_message()
        self._set_current_text(answer)

    def append_answer_token(self, token: str) -> None:
        if not token:
            return
        self._ensure_assistant_message()
        current = str(self._messages[-1].get("text", ""))
        self._set_current_text(current + token)

    def set_documents(self, documents: list[object]) -> None:
        self._ensure_assistant_message()
        self._set_current_documents(documents)

    def set_status(self, text: str, state: str = "normal") -> None:
        self.status_label.setText(text)
        self.status_label.setProperty("state", state)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def set_error(self, text: str) -> None:
        self.set_status(text, "error")

    def set_accent_color(self, color: str) -> None:
        self._accent_color = _valid_color(color)
        self._apply_accent_styles()

    def set_theme(self, theme: str) -> None:
        self._theme = str(theme).strip().lower()
        for message in self._messages:
            self._apply_message_metrics(message)
        self._apply_accent_styles()

    def set_text_scale(self, text_scale: float) -> None:
        self._text_scale = max(0.85, min(1.35, float(text_scale)))
        scale = self._text_scale
        self.main_layout.setContentsMargins(
            self._scaled(20),
            self._scaled(16),
            self._scaled(20),
            self._scaled(16),
        )
        self.main_layout.setSpacing(self._scaled(10))
        self.messages_layout.setContentsMargins(
            self._scaled(16),
            self._scaled(18),
            self._scaled(16),
            self._scaled(18),
        )
        self.messages_layout.setSpacing(self._scaled(14))
        self.empty_layout.setContentsMargins(0, self._scaled(72), 0, 0)
        self.empty_layout.setSpacing(self._scaled(8))
        self.input_frame.setMaximumWidth(self._scaled(CONTENT_MAX_WIDTH))
        self.input_layout.setContentsMargins(self._scaled(10), self._scaled(8), self._scaled(8), self._scaled(8))
        send_size = self._scaled(36)
        self.send_button.setFixedSize(send_size, send_size)
        for message in self._messages:
            self._apply_message_metrics(message)
        self._apply_accent_styles()

    def _apply_accent_styles(self) -> None:
        if self._theme == "dark":
            bubble_bg = _mix(self._accent_color, "#000000", 0.25)
            bubble_border = _mix(self._accent_color, "#000000", 0.05)
            button_hover = _mix(self._accent_color, "#ffffff", 0.15)
            disabled_bg = _mix(self._accent_color, "#302e3a", 0.7)
            disabled_border = _mix(self._accent_color, "#302e3a", 0.55)
        else:
            bubble_bg = _mix(self._accent_color, "#ffffff", 0.62)
            bubble_border = _mix(self._accent_color, "#ffffff", 0.38)
            button_hover = _mix(self._accent_color, "#000000", 0.16)
            disabled_bg = _mix(self._accent_color, "#ffffff", 0.75)
            disabled_border = _mix(self._accent_color, "#ffffff", 0.6)
        bubble_text = _text_for_background(bubble_bg)
        button_text = _text_for_background(self._accent_color)

        self.setStyleSheet(
            f"""
            QFrame#userBubble {{
                background: {bubble_bg};
                border: 1px solid {bubble_border};
                border-radius: {self._scaled(18)}px;
            }}
            QFrame#userBubble QTextBrowser#bubbleText {{
                color: {bubble_text};
            }}
            QPushButton#chatSendButton {{
                background: {self._accent_color};
                color: {button_text};
                border: 1px solid {self._accent_color};
                border-radius: {self._scaled(16)}px;
                padding: 0;
                font-weight: 650;
            }}
            QPushButton#chatSendButton:hover {{
                background: {button_hover};
                border-color: {button_hover};
            }}
            QPushButton#chatSendButton:disabled {{
                background: {disabled_bg};
                color: #ffffff;
                border-color: {disabled_border};
            }}
            """
        )

    def _submit_query(self) -> None:
        query = self.query_input.text().strip()
        if not query:
            self.set_status("Введите вопрос", "warning")
            return
        self.query_submitted.emit(query)

    def _build_empty_state(self) -> QWidget:
        container = QWidget(self.scroll_content)
        container.setObjectName("emptyState")
        self.empty_layout = QVBoxLayout(container)
        self.empty_layout.setContentsMargins(0, 72, 0, 0)
        self.empty_layout.setSpacing(8)

        title = QLabel("Задайте вопрос", container)
        title.setObjectName("emptyTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle = QLabel("Ответ будет построен по локальному индексу документов.", container)
        subtitle.setObjectName("emptySubtitle")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setWordWrap(True)

        self.empty_layout.addWidget(title)
        self.empty_layout.addWidget(subtitle)
        return container

    def _hide_empty_state(self) -> None:
        if self.empty_state.isVisible():
            self.empty_state.hide()

    def _add_message(self, role: str, text: str) -> None:
        row = QWidget(self.scroll_content)
        row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)

        column = QWidget(row)
        column.setMaximumWidth(CONTENT_MAX_WIDTH)
        column.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(10)

        bubble = QFrame(column)
        bubble.setObjectName("userBubble" if role == "user" else "assistantBubble")
        bubble.setMaximumWidth(1080 if role == "user" else CONTENT_MAX_WIDTH)
        bubble.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        if role == "user":
            bubble.setMinimumWidth(360)
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(18, 14, 18, 14)

        text_label = MessageText(text, bubble)
        bubble_layout.addWidget(text_label)

        attachments_container = QWidget(column)
        attachments_layout = QVBoxLayout(attachments_container)
        attachments_layout.setContentsMargins(0, 0, 0, 0)
        attachments_layout.setSpacing(6)
        attachments_container.hide()

        if role == "user":
            column_layout.addWidget(bubble, 0, Qt.AlignmentFlag.AlignRight)
        else:
            column_layout.addWidget(bubble)
        column_layout.addWidget(attachments_container)

        row_layout.addStretch(1)
        row_layout.addWidget(column, 1)
        row_layout.addStretch(1)

        self.messages_layout.insertWidget(max(self.messages_layout.count() - 1, 0), row)
        message = {
            "role": role,
            "text": text,
            "documents": [],
            "row": row,
            "column": column,
            "column_layout": column_layout,
            "bubble": bubble,
            "bubble_layout": bubble_layout,
            "text_label": text_label,
            "attachments_container": attachments_container,
            "attachments_layout": attachments_layout,
        }
        self._messages.append(message)
        self._apply_message_metrics(message)

    def _ensure_assistant_message(self) -> None:
        self._hide_empty_state()
        if not self._messages or self._messages[-1]["role"] != "assistant":
            self._add_message("assistant", "")

    def _set_current_text(self, text: str) -> None:
        self._messages[-1]["text"] = text
        label = self._messages[-1]["text_label"]
        if isinstance(label, MessageText):
            label.set_message_text(text)
        self._scroll_to_bottom()

    def _set_current_documents(self, documents: list[object]) -> None:
        self._messages[-1]["documents"] = documents
        container = self._messages[-1]["attachments_container"]
        layout = self._messages[-1]["attachments_layout"]
        if not isinstance(container, QWidget) or not isinstance(layout, QVBoxLayout):
            return

        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        seen_paths: set[str] = set()
        for document in documents:
            file_path = str(self._value(document, "file_path", "")).strip()
            if not file_path or file_path in seen_paths:
                continue
            seen_paths.add(file_path)
            attachment = FileAttachmentWidget(file_path, theme=self._theme, parent=container)
            attachment.set_text_scale(self._text_scale)
            layout.addWidget(attachment)

        container.setVisible(bool(seen_paths))
        self._scroll_to_bottom()

    @staticmethod
    def _value(item: object, key: str, default: object = None) -> object:
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    def _apply_message_metrics(self, message: dict[str, object]) -> None:
        role = str(message.get("role", ""))
        column = message.get("column")
        column_layout = message.get("column_layout")
        bubble = message.get("bubble")
        bubble_layout = message.get("bubble_layout")
        attachments_layout = message.get("attachments_layout")
        text_label = message.get("text_label")
        if isinstance(column, QWidget):
            column.setMaximumWidth(self._scaled(CONTENT_MAX_WIDTH))
        if isinstance(column_layout, QVBoxLayout):
            column_layout.setSpacing(self._scaled(10))
        if isinstance(bubble, QFrame):
            bubble.setMaximumWidth(self._scaled(1080 if role == "user" else CONTENT_MAX_WIDTH))
            if role == "user":
                bubble.setMinimumWidth(self._scaled(360))
        if isinstance(bubble_layout, QVBoxLayout):
            bubble_layout.setContentsMargins(
                self._scaled(18),
                self._scaled(14),
                self._scaled(18),
                self._scaled(14),
            )
        if isinstance(attachments_layout, QVBoxLayout):
            attachments_layout.setSpacing(self._scaled(6))
            for index in range(attachments_layout.count()):
                widget = attachments_layout.itemAt(index).widget()
                if isinstance(widget, FileAttachmentWidget):
                    widget.set_theme(self._theme)
                    widget.set_text_scale(self._text_scale)
        if isinstance(text_label, MessageText):
            text_label._sync_height()

    def _scaled(self, value: int) -> int:
        return max(1, round(value * self._text_scale))

    def _scroll_to_bottom(self) -> None:
        QTimer.singleShot(0, self._scroll_to_bottom_now)

    def _scroll_to_bottom_now(self) -> None:
        bar = self.scroll_area.verticalScrollBar()
        bar.setValue(bar.maximum())

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.query_input.clear()
            return
        super().keyPressEvent(event)
