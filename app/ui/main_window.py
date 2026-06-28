"""Main PyQt6 window for the desktop RAG indexer."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from PyQt6.QtCore import Qt, QThread, QTimer
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QMessageBox, QStackedWidget, QWidget

from app.ui.app_settings_widget import AppSettingsWidget
from app.ui.chat_widget import ChatWidget
from app.ui.folder_selection_widget import FolderSelectionWidget
from app.ui.indexed_files_widget import IndexedFilesWidget
from app.ui.logs_widget import LogsWidget
from app.ui.sidebar_widget import SidebarWidget
from app.ui.theme_manager import apply_theme, get_icon
from app.ui.user_settings import (
    MAX_TEXT_SCALE,
    MIN_TEXT_SCALE,
    TEXT_SCALE_STEP,
    UserSettingsStore,
    WindowState,
)
from app.config import get_settings
from app.ui.workers import AskWorker, IndexingWorker, StartupWorker, shutdown_persistent_ask_process


class MainWindow(QMainWindow):
    """Top-level desktop UI."""

    def __init__(self, settings_store: UserSettingsStore, parent=None):
        super().__init__(parent)
        self.settings_store = settings_store
        self._index_thread: QThread | None = None
        self._index_worker: IndexingWorker | None = None
        self._ask_thread: QThread | None = None
        self._ask_worker: AskWorker | None = None
        self._startup_thread: QThread | None = None
        self._startup_worker: StartupWorker | None = None
        self._ollama_process: subprocess.Popen[object] | None = None
        self._ollama_launch_in_progress = False
        self._ollama_prompt_active = False
        self._ollama_launch_checks_remaining = 0
        self._last_loaded_documents_count = 0
        self._current_page = "chat"

        self.setWindowTitle("TextRiser")
        self.setWindowIcon(get_icon("app", self.settings_store.settings.theme))
        window_state = self.settings_store.settings.window
        self.resize(window_state.width, window_state.height)

        self.sidebar = SidebarWidget(
            theme=self.settings_store.settings.theme,
            developer_mode=self.settings_store.settings.developer_mode,
            parent=self,
        )
        self.sidebar.page_requested.connect(self._navigate)

        self.stack = QStackedWidget(self)
        self.stack.setObjectName("MainContentStack")

        self.chat_widget = ChatWidget(
            parent=self,
            accent_color=self.settings_store.settings.accent_color,
            theme=self.settings_store.settings.theme,
        )
        self.chat_widget.query_submitted.connect(self._start_ask)

        self.indexed_files_widget = IndexedFilesWidget(theme=self.settings_store.settings.theme, parent=self)
        self.indexed_files_widget.reindex_requested.connect(self._start_indexing)

        self.folder_selection_widget = FolderSelectionWidget(self.settings_store, parent=self)
        self.folder_selection_widget.settings_changed.connect(self._on_settings_changed)

        self.app_settings_widget = AppSettingsWidget(self.settings_store, parent=self)
        self.app_settings_widget.settings_changed.connect(self._on_settings_changed)
        self.app_settings_widget.index_requested.connect(self._start_indexing)

        self.logs_widget = LogsWidget(parent=self)

        self._pages: dict[str, QWidget] = {
            "chat": self.chat_widget,
            "indexed": self.indexed_files_widget,
            "folders": self.folder_selection_widget,
            "settings": self.app_settings_widget,
            "logs": self.logs_widget,
        }
        for page in self._pages.values():
            self.stack.addWidget(page)

        central = QWidget(self)
        central.setObjectName("AppRoot")
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.sidebar)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self._navigate("chat")
        self._apply_settings_to_ui()
        self.statusBar().showMessage("Запуск приложения")
        self.chat_widget.set_status("Запуск приложения")
        QTimer.singleShot(0, self._start_startup_tasks)

    def _start_startup_tasks(self) -> None:
        if self._startup_thread is not None and self._startup_thread.isRunning():
            return
        thread = QThread(self)
        worker = StartupWorker()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.status_changed.connect(self._on_startup_status)
        worker.ollama_unavailable.connect(self._on_ollama_unavailable)
        worker.error.connect(self._on_startup_error)
        worker.finished.connect(self._on_startup_finished)
        worker.finished.connect(lambda _result: thread.quit())
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._clear_startup_thread_refs(thread))

        self._startup_thread = thread
        self._startup_worker = worker
        thread.start()

    def _on_startup_status(self, message: str) -> None:
        self.chat_widget.set_status(message)
        self.statusBar().showMessage(message)

    def _on_startup_error(self, message: str) -> None:
        self.chat_widget.set_status(message, "error")
        self.statusBar().showMessage(message)

    def _on_startup_finished(self, result: object) -> None:
        if isinstance(result, dict) and result.get("answer_service_ready"):
            documents = int(result.get("documents", 0) or 0)
            self._last_loaded_documents_count = documents
            if self._ollama_launch_in_progress or self._ollama_prompt_active:
                message = f"База загружена, документов: {documents}. Ожидаю запуск Ollama"
            elif result.get("ollama_running"):
                message = f"Готово: база загружена, документов: {documents}"
            else:
                message = f"База загружена, документов: {documents}"
            self.chat_widget.set_status(message)
            self.statusBar().showMessage(message)

    def _clear_startup_thread_refs(self, thread: QThread) -> None:
        if self._startup_thread is thread:
            self._startup_thread = None
            self._startup_worker = None

    def _on_ollama_unavailable(self, message: str) -> None:
        self._ollama_prompt_active = True
        self.chat_widget.set_status("Ollama не запущена", "warning")
        box = QMessageBox(self)
        box.setWindowTitle("Ollama не запущена")
        box.setText(
            f"{message}\n\n"
            "Запустить Ollama сейчас?\n"
            "Если Ollama уже запущена как фоновое приложение или служба, выберите «Нет»."
        )
        yes_button = box.addButton("Да", QMessageBox.ButtonRole.YesRole)
        box.addButton("Нет", QMessageBox.ButtonRole.NoRole)
        box.setDefaultButton(yes_button)
        box.exec()
        self._ollama_prompt_active = False
        if box.clickedButton() is yes_button:
            self._start_ollama_process()
        else:
            documents = self._last_loaded_documents_count
            status = f"База загружена, документов: {documents}. Ollama не запущена"
            self.chat_widget.set_status(status, "warning")
            self.statusBar().showMessage(status)

    def _start_ollama_process(self) -> None:
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
            self._ollama_process = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            self.chat_widget.set_status("Запускаю Ollama")
            self.statusBar().showMessage("Запускаю Ollama")
            self._ollama_launch_in_progress = True
            self._ollama_launch_checks_remaining = 15
            QTimer.singleShot(1000, self._check_ollama_after_launch)
        except FileNotFoundError:
            QMessageBox.critical(
                self,
                "Ollama",
                "Команда ollama не найдена. Установите Ollama или добавьте её в PATH.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ollama", f"Не удалось запустить Ollama: {exc}")

    def _check_ollama_after_launch(self) -> None:
        settings = get_settings()
        try:
            import requests

            response = requests.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
            if response.ok:
                self._ollama_launch_in_progress = False
                self._ollama_launch_checks_remaining = 0
                self.chat_widget.set_status("Ollama запущена, загружаю сервис ответов")
                self.statusBar().showMessage("Ollama запущена, загружаю сервис ответов")
                QTimer.singleShot(0, self._start_startup_tasks)
                return
        except Exception:
            pass

        self._ollama_launch_checks_remaining -= 1
        if self._ollama_launch_checks_remaining > 0:
            self.chat_widget.set_status("Ollama запускается", "warning")
            self.statusBar().showMessage("Ollama запускается")
            QTimer.singleShot(2000, self._check_ollama_after_launch)
            return

        self._ollama_launch_in_progress = False
        process_running = self._ollama_process is not None and self._ollama_process.poll() is None
        if process_running:
            message = "Процесс Ollama запущен, но API пока недоступен"
        else:
            message = "Ollama не запустилась или API недоступен"
        self.chat_widget.set_status(message, "warning")
        self.statusBar().showMessage(message)

    def _navigate(self, page_key: str) -> None:
        if page_key == "logs" and not self.settings_store.settings.developer_mode:
            return
        page = self._pages.get(page_key)
        if page is None:
            return
        self._current_page = page_key
        self.stack.setCurrentWidget(page)
        self.sidebar.set_active_page(page_key)
        self.indexed_files_widget.set_active(page_key == "indexed")

    def _enabled_roots(self) -> list[Path]:
        return [Path(root.path) for root in self.settings_store.settings.index_roots if root.enabled]

    def _start_indexing(self, force_reindex: bool, clear_index: bool) -> None:
        if self._index_thread is not None and self._index_thread.isRunning():
            self.statusBar().showMessage("Индексация уже выполняется")
            return

        roots = self._enabled_roots()
        if not roots:
            QMessageBox.warning(
                self,
                "Индексация",
                "Выберите и включите хотя бы одну директорию на странице выбора папок.",
            )
            self._navigate("folders")
            return

        if clear_index:
            answer = QMessageBox.question(
                self,
                "Очистка индекса",
                "Очистить текущий индекс перед запуском индексации?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        self._set_indexing_actions_enabled(False)
        self.indexed_files_widget.begin_indexing(force_reindex=force_reindex)
        self.statusBar().showMessage("Запуск индексации")

        thread = QThread(self)
        worker = IndexingWorker(
            roots,
            force_reindex=force_reindex,
            clear_index=clear_index,
            user_settings=self.settings_store.settings,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.status_changed.connect(self.statusBar().showMessage)
        worker.progress.connect(self._on_index_progress)
        worker.error.connect(self._on_index_error)
        worker.finished.connect(self._on_index_finished)
        worker.finished.connect(lambda _summary: thread.quit())
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._clear_index_thread_refs(thread))

        self._index_thread = thread
        self._index_worker = worker
        thread.start()

    def _on_index_progress(self, payload: object) -> None:
        self.indexed_files_widget.update_index_progress(payload)
        if not isinstance(payload, dict):
            return
        phase = str(payload.get("phase", "progress"))
        processed = int(payload.get("processed", 0) or 0)
        total = int(payload.get("total", 0) or 0)
        summary = payload.get("summary", {})
        if not isinstance(summary, dict):
            summary = {}

        if phase == "processing":
            file_name = Path(str(payload.get("file_path", ""))).name
            self.statusBar().showMessage(f"Индексация {processed}/{total}: {file_name}")
            return

        if phase in {"progress", "finished", "scan_finished"}:
            indexed = summary.get("indexed", 0)
            skipped = summary.get("skipped", 0)
            errors = summary.get("errors", 0)
            self.statusBar().showMessage(
                f"Индексация {processed}/{total} | индексировано={indexed} пропущено={skipped} ошибок={errors}"
            )

    def _on_index_error(self, message: str) -> None:
        self.statusBar().showMessage(f"Ошибка индексации: {message}")
        QMessageBox.critical(self, "Индексация", message)

    def _on_index_finished(self, summary: object) -> None:
        self._set_indexing_actions_enabled(True)
        self.indexed_files_widget.finish_indexing()
        if isinstance(summary, dict):
            message = (
                "Индексация завершена: "
                f"найдено={summary.get('found', 0)} индексировано={summary.get('indexed', 0)} "
                f"пропущено={summary.get('skipped', 0)} ошибок={summary.get('errors', 0)}"
            )
            self.statusBar().showMessage(message)
            self.chat_widget.set_status(message, "error" if int(summary.get("errors", 0) or 0) else "normal")
        else:
            self.statusBar().showMessage("Индексация завершена")
            self.chat_widget.set_status("Индексация завершена")

    def _clear_index_thread_refs(self, thread: QThread) -> None:
        if self._index_thread is thread:
            self._index_thread = None
            self._index_worker = None

    def _set_indexing_actions_enabled(self, enabled: bool) -> None:
        self.indexed_files_widget.set_indexing_enabled(enabled)
        self.app_settings_widget.set_indexing_enabled(enabled)

    def _start_ask(self, query: str) -> None:
        if self._ask_thread is not None and self._ask_thread.isRunning():
            self.chat_widget.set_status("Дождитесь завершения текущего ответа", "warning")
            return

        settings = self.settings_store.settings
        self.chat_widget.start_exchange(query)
        self.chat_widget.set_busy(True)
        self.statusBar().showMessage("Запрос отправлен")

        thread = QThread(self)
        worker = AskWorker(
            query,
            top_n_docs=settings.rag_top_n_docs,
            top_k_chunks=settings.rag_top_k_chunks,
            max_context_chunks=settings.rag_max_context_chunks,
            max_context_chars=settings.rag_max_context_chars,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.status_changed.connect(self._on_ask_status)
        worker.token_received.connect(self.chat_widget.append_answer_token)
        worker.results_ready.connect(self.chat_widget.set_documents)
        worker.answer_ready.connect(self.chat_widget.set_answer)
        worker.error.connect(self._on_ask_error)
        worker.finished.connect(self._on_ask_finished)
        worker.finished.connect(lambda _response: thread.quit())
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._clear_ask_thread_refs(thread))

        self._ask_thread = thread
        self._ask_worker = worker
        thread.start()

    def _on_ask_status(self, message: str) -> None:
        lowered = message.lower()
        state = "warning" if "failed" in lowered or "не удалось" in lowered else "normal"
        self.chat_widget.set_status(message, state)
        self.statusBar().showMessage(message)

    def _on_ask_error(self, message: str) -> None:
        self.chat_widget.set_error(f"Ошибка: {message}")
        self.statusBar().showMessage(f"Ошибка ответа: {message}")

    def _on_ask_finished(self, _response: object) -> None:
        self.chat_widget.set_busy(False)

    def _clear_ask_thread_refs(self, thread: QThread) -> None:
        if self._ask_thread is thread:
            self._ask_thread = None
            self._ask_worker = None

    def _on_settings_changed(self, _settings: object) -> None:
        self._apply_settings_to_ui()
        self.statusBar().showMessage("Настройки сохранены")

    def _apply_settings_to_ui(self) -> None:
        settings = self.settings_store.settings
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, settings)
            app.setWindowIcon(get_icon("app", settings.theme))
        self.setWindowIcon(get_icon("app", settings.theme))
        self.sidebar.set_theme(settings.theme)
        self.sidebar.set_developer_mode(settings.developer_mode)
        self.sidebar.set_text_scale(settings.text_scale)
        self.chat_widget.set_theme(settings.theme)
        self.chat_widget.set_accent_color(settings.accent_color)
        self.chat_widget.set_text_scale(settings.text_scale)
        self.indexed_files_widget.set_theme(settings.theme)
        self.app_settings_widget.refresh_from_store()
        if not settings.developer_mode and self._current_page == "logs":
            self._navigate("chat")

    def _adjust_text_scale(self, delta: float) -> None:
        settings = self.settings_store.settings
        next_scale = round(min(MAX_TEXT_SCALE, max(MIN_TEXT_SCALE, settings.text_scale + delta)), 2)
        if next_scale == settings.text_scale:
            return
        settings.text_scale = next_scale
        self.settings_store.save()
        self._apply_settings_to_ui()
        self.statusBar().showMessage(f"Масштаб текста: {round(next_scale * 100)}%")

    def keyPressEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.key() in {Qt.Key.Key_Equal, Qt.Key.Key_Plus}:
                self._adjust_text_scale(TEXT_SCALE_STEP)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Minus:
                self._adjust_text_scale(-TEXT_SCALE_STEP)
                event.accept()
                return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta:
                self._adjust_text_scale(TEXT_SCALE_STEP if delta > 0 else -TEXT_SCALE_STEP)
                event.accept()
                return
        super().wheelEvent(event)

    def closeEvent(self, event) -> None:
        shutdown_persistent_ask_process()
        self._stop_started_ollama_process()
        size = self.size()
        self.settings_store.settings.window = WindowState(width=size.width(), height=size.height())
        self.settings_store.save()
        super().closeEvent(event)

    def _stop_started_ollama_process(self) -> None:
        process = self._ollama_process
        self._ollama_process = None
        if process is None or process.poll() is not None:
            return
        try:
            if sys.platform.startswith("win"):
                # On Windows, terminating the parent ollama process leaves runners running.
                # 'taskkill /F /T' kills the process and all of its child processes.
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                process.terminate()
                process.wait(timeout=3)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass
