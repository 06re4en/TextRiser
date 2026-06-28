"""Application settings page for theme, indexing actions, and RAG limits."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.ui.user_settings import (
    DEFAULT_RAG_MAX_CONTEXT_CHARS,
    DEFAULT_RAG_MAX_CONTEXT_CHUNKS,
    DEFAULT_RAG_TOP_K_CHUNKS,
    DEFAULT_RAG_TOP_N_DOCS,
    MAX_TEXT_SCALE,
    MIN_TEXT_SCALE,
    SUPPORTED_THEMES,
    UserSettingsStore,
)


class AppSettingsWidget(QWidget):
    """Standalone settings page stored through UserSettingsStore."""

    settings_changed = pyqtSignal(object)
    index_requested = pyqtSignal(bool, bool)

    def __init__(self, settings_store: UserSettingsStore, parent=None):
        super().__init__(parent)
        self.setObjectName("PageSurface")
        self.store = settings_store
        self._syncing = False

        title = QLabel("Настройки", self)
        title.setObjectName("pageTitle")
        subtitle = QLabel("Внешний вид, индексация, параметры поиска и режим разработчика.", self)
        subtitle.setObjectName("pageSubtitle")

        header = QVBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        header.addWidget(title)
        header.addWidget(subtitle)

        panel = QFrame(self)
        panel.setObjectName("sectionPanel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setSpacing(16)
        panel_layout.addWidget(self._build_appearance_group())
        panel_layout.addWidget(self._build_indexing_group())
        panel_layout.addWidget(self._build_rag_group())
        panel_layout.addWidget(self._build_developer_group())
        panel_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        layout.addLayout(header)
        layout.addWidget(panel, 1)

        self.refresh_from_store()

    def _build_appearance_group(self) -> QGroupBox:
        group = QGroupBox("Внешний вид", self)
        layout = QGridLayout(group)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(12)

        self.theme_combo = QComboBox(group)
        for theme, label in (("light", "Светлая"), ("dark", "Тёмная")):
            if theme not in SUPPORTED_THEMES:
                continue
            self.theme_combo.addItem(label, theme)
        self.theme_combo.currentTextChanged.connect(self._on_appearance_changed)

        self.accent_button = QPushButton(group)
        self.accent_button.setObjectName("accentColorButton")
        self.accent_button.clicked.connect(self._choose_accent_color)

        self.text_scale_slider = QSlider(group)
        self.text_scale_slider.setOrientation(Qt.Orientation.Horizontal)
        self.text_scale_slider.setRange(round(MIN_TEXT_SCALE * 100), round(MAX_TEXT_SCALE * 100))
        self.text_scale_slider.setSingleStep(5)
        self.text_scale_slider.setPageStep(5)
        self.text_scale_slider.valueChanged.connect(self._on_text_scale_changed)
        self.text_scale_label = QLabel(group)
        self.text_scale_label.setObjectName("mutedLabel")

        self.scale_down_button = QPushButton("-", group)
        self.scale_up_button = QPushButton("+", group)
        self.scale_down_button.setFixedWidth(36)
        self.scale_up_button.setFixedWidth(36)
        self.scale_down_button.clicked.connect(lambda: self._step_scale(-5))
        self.scale_up_button.clicked.connect(lambda: self._step_scale(5))

        scale_row = QHBoxLayout()
        scale_row.setContentsMargins(0, 0, 0, 0)
        scale_row.setSpacing(8)
        scale_row.addWidget(self.scale_down_button)
        scale_row.addWidget(self.text_scale_slider, 1)
        scale_row.addWidget(self.scale_up_button)
        scale_row.addWidget(self.text_scale_label)

        layout.addWidget(QLabel("Тема", group), 0, 0)
        layout.addWidget(self.theme_combo, 0, 1)
        layout.addWidget(QLabel("Акцентный цвет", group), 1, 0)
        layout.addWidget(self.accent_button, 1, 1)
        layout.addWidget(QLabel("Масштаб текста", group), 2, 0)
        layout.addLayout(scale_row, 2, 1)
        layout.setColumnStretch(1, 1)
        return group

    def _build_indexing_group(self) -> QGroupBox:
        group = QGroupBox("Индексация", self)
        layout = QHBoxLayout(group)
        layout.setSpacing(10)

        self.index_button = QPushButton("Индексировать", group)
        self.index_button.setObjectName("primaryButton")
        self.force_index_button = QPushButton("Переиндексировать всё", group)
        self.clear_index_button = QPushButton("Очистить индекс", group)
        self.clear_index_button.setObjectName("dangerButton")

        self.index_button.clicked.connect(lambda: self.index_requested.emit(False, False))
        self.force_index_button.clicked.connect(lambda: self.index_requested.emit(True, False))
        self.clear_index_button.clicked.connect(lambda: self.index_requested.emit(True, True))

        layout.addWidget(self.index_button)
        layout.addWidget(self.force_index_button)
        layout.addWidget(self.clear_index_button)
        layout.addStretch(1)
        return group

    def _build_rag_group(self) -> QGroupBox:
        group = QGroupBox("Поиск и ответы", self)
        layout = QGridLayout(group)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(10)

        self.top_n_docs_spin = self._build_spinbox(1, 50)
        self.top_k_chunks_spin = self._build_spinbox(1, 200)
        self.max_context_chunks_spin = self._build_spinbox(1, 200)
        self.max_context_chars_spin = self._build_spinbox(1000, 500000)
        self.max_context_chars_spin.setSingleStep(1000)
        self.reset_rag_button = QPushButton("Сбросить параметры ответа", group)
        self.reset_rag_button.clicked.connect(self._reset_rag_defaults)

        rows = (
            ("Документов в ответе", self.top_n_docs_spin),
            ("Фрагментов для поиска", self.top_k_chunks_spin),
            ("Фрагментов в контексте", self.max_context_chunks_spin),
            ("Лимит символов контекста", self.max_context_chars_spin),
        )
        for row, (label, spinbox) in enumerate(rows):
            layout.addWidget(QLabel(label, group), row, 0)
            layout.addWidget(spinbox, row, 1)
        layout.addWidget(self.reset_rag_button, len(rows), 1)
        layout.setColumnStretch(1, 1)
        return group

    def _build_developer_group(self) -> QGroupBox:
        group = QGroupBox("Режим разработчика", self)
        layout = QVBoxLayout(group)
        self.developer_mode_checkbox = QCheckBox("Показывать инструменты разработчика", group)
        self.developer_mode_checkbox.stateChanged.connect(self._on_developer_mode_changed)
        layout.addWidget(self.developer_mode_checkbox)
        return group

    def _build_spinbox(self, minimum: int, maximum: int) -> QSpinBox:
        spinbox = QSpinBox(self)
        spinbox.setRange(minimum, maximum)
        spinbox.valueChanged.connect(self._on_rag_changed)
        return spinbox

    def refresh_from_store(self) -> None:
        self._syncing = True
        try:
            settings = self.store.settings
            index = self.theme_combo.findData(settings.theme)
            if index >= 0:
                self.theme_combo.setCurrentIndex(index)
            self.text_scale_slider.setValue(round(settings.text_scale * 100))
            self.text_scale_label.setText(f"{round(settings.text_scale * 100)}%")
            self.developer_mode_checkbox.setChecked(settings.developer_mode)
            self.top_n_docs_spin.setValue(settings.rag_top_n_docs)
            self.top_k_chunks_spin.setValue(settings.rag_top_k_chunks)
            self.max_context_chunks_spin.setValue(settings.rag_max_context_chunks)
            self.max_context_chars_spin.setValue(settings.rag_max_context_chars)
            self._refresh_accent_button(settings.accent_color)
        finally:
            self._syncing = False

    def set_indexing_enabled(self, enabled: bool) -> None:
        self.index_button.setEnabled(enabled)
        self.force_index_button.setEnabled(enabled)
        self.clear_index_button.setEnabled(enabled)

    def _step_scale(self, delta: int) -> None:
        next_value = min(
            self.text_scale_slider.maximum(),
            max(self.text_scale_slider.minimum(), self.text_scale_slider.value() + delta),
        )
        self.text_scale_slider.setValue(next_value)

    def _on_appearance_changed(self, _value: str = "") -> None:
        if self._syncing:
            return
        self.store.settings.theme = str(self.theme_combo.currentData() or "dark")
        self._refresh_accent_button(self.store.settings.accent_color)
        self._save_and_emit()

    def _on_text_scale_changed(self, value: int) -> None:
        self.text_scale_label.setText(f"{value}%")
        if self._syncing:
            return
        self.store.settings.text_scale = round(value / 100, 2)
        self._save_and_emit()

    def _choose_accent_color(self) -> None:
        current = QColor(self.store.settings.accent_color)
        selected = QColorDialog.getColor(current, self, "Акцентный цвет")
        if not selected.isValid():
            return
        self.store.settings.accent_color = selected.name()
        self._refresh_accent_button(self.store.settings.accent_color)
        self._save_and_emit()

    def _on_rag_changed(self, _value: int = 0) -> None:
        if self._syncing:
            return
        settings = self.store.settings
        settings.rag_top_n_docs = self.top_n_docs_spin.value()
        settings.rag_top_k_chunks = self.top_k_chunks_spin.value()
        settings.rag_max_context_chunks = self.max_context_chunks_spin.value()
        settings.rag_max_context_chars = self.max_context_chars_spin.value()
        self._save_and_emit()

    def _reset_rag_defaults(self) -> None:
        settings = self.store.settings
        settings.rag_top_n_docs = DEFAULT_RAG_TOP_N_DOCS
        settings.rag_top_k_chunks = DEFAULT_RAG_TOP_K_CHUNKS
        settings.rag_max_context_chunks = DEFAULT_RAG_MAX_CONTEXT_CHUNKS
        settings.rag_max_context_chars = DEFAULT_RAG_MAX_CONTEXT_CHARS
        self.store.save()
        self.refresh_from_store()
        self.settings_changed.emit(self.store.settings)

    def _on_developer_mode_changed(self, _state: int = 0) -> None:
        if self._syncing:
            return
        self.store.settings.developer_mode = self.developer_mode_checkbox.isChecked()
        self._save_and_emit()

    def _save_and_emit(self) -> None:
        self.store.save()
        self.settings_changed.emit(self.store.settings)

    def _refresh_accent_button(self, color: str) -> None:
        theme = self.store.settings.theme
        background = "#24232d" if theme == "dark" else "#ffffff"
        text = "#f4f2f8" if theme == "dark" else "#111827"
        border = "#302e3a" if theme == "dark" else "#d8dee8"
        self.accent_button.setText(color)
        self.accent_button.setStyleSheet(
            "QPushButton#accentColorButton {"
            f"background: {background};"
            f"color: {text};"
            f"border: 1px solid {border};"
            f"border-left: 18px solid {color};"
            "border-radius: 8px;"
            "padding: 8px 12px;"
            "text-align: left;"
            "}"
        )
