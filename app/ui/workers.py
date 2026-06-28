"""Background workers for long-running UI actions."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Callable, Iterable
from uuid import uuid4

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from app.config import get_settings
from app.ui.user_settings import UserSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UI_PROGRESS_PREFIX = "__RAG_UI_PROGRESS__ "
_ASK_PROCESS: "PersistentAskProcess | None" = None


def _default_indexing_summary() -> dict[str, int]:
    return {
        "found": 0,
        "indexed": 0,
        "skipped": 0,
        "errors": 0,
        "deleted": 0,
        "new": 0,
        "modified": 0,
        "unchanged": 0,
        "repaired": 0,
        "config_changed": 0,
        "content_skipped": 0,
        "forced": 0,
    }


def _worker_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("USE_TF", "0")
    env.setdefault("TRANSFORMERS_NO_TF", "1")
    env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return env


def _format_process_failure(action: str, return_code: int, output: str) -> str:
    tail = "\n".join(output.splitlines()[-20:]).strip()
    if return_code in {3221225477, -1073741819}:
        reason = "ошибка доступа в ML-бэкенде"
    elif return_code in {3221226505, -1073740791}:
        reason = "аварийное завершение ML-бэкенда"
    else:
        reason = f"код выхода {return_code}"
    return f"{action}: ошибка ({reason})" + (f"\n\n{tail}" if tail else "")


class PersistentAskProcess:
    """Long-lived isolated Python process for RAG question answering."""

    def __init__(self):
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._ready = False

    def warmup(self, *, status_callback: Callable[[str], None] | None = None) -> None:
        """Start the answer process and wait until it has loaded its services."""
        with self._lock:
            if status_callback is not None:
                status_callback("Подготовка сервиса ответов")
            self._ensure_started()
            if self._ready:
                if status_callback is not None:
                    status_callback("Сервис ответов готов")
                return

            process = self._process
            if process is None or process.stdout is None:
                raise RuntimeError("Сервис ответов недоступен")

            output_lines: list[str] = []
            for line in process.stdout:
                line = line.rstrip()
                output_lines.append(line)
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue

                event_type = event.get("type")
                if event_type == "ready":
                    self._ready = True
                    if status_callback is not None:
                        status_callback("Сервис ответов готов")
                    return
                if event_type == "fatal":
                    self._mark_dead()
                    raise RuntimeError(str(event.get("message", "Не удалось запустить сервис ответов")))

            return_code = process.poll()
            self._mark_dead()
            raise RuntimeError(
                _format_process_failure(
                    "Сервис ответов",
                    return_code if return_code is not None else -1,
                    "\n".join(output_lines),
                )
            )

    def ask(
        self,
        *,
        query: str,
        top_n_docs: int,
        top_k_chunks: int,
        max_context_chunks: int,
        max_context_chars: int,
        status_callback: Callable[[str], None],
        token_callback: Callable[[str], None],
    ) -> dict[str, object]:
        with self._lock:
            return self._ask_locked(
                query=query,
                top_n_docs=top_n_docs,
                top_k_chunks=top_k_chunks,
                max_context_chunks=max_context_chunks,
                max_context_chars=max_context_chars,
                status_callback=status_callback,
                token_callback=token_callback,
            )

    def shutdown(self) -> None:
        process = self._process
        self._process = None
        self._ready = False
        if process is None:
            return
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=3)
        except Exception:
            try:
                process.terminate()
            except Exception:
                pass

    def _ask_locked(
        self,
        *,
        query: str,
        top_n_docs: int,
        top_k_chunks: int,
        max_context_chunks: int,
        max_context_chars: int,
        status_callback: Callable[[str], None],
        token_callback: Callable[[str], None],
    ) -> dict[str, object]:
        self._ensure_started()
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise RuntimeError("Сервис ответов недоступен")

        request_id = uuid4().hex
        command = {
            "type": "ask",
            "id": request_id,
            "query": query,
            "top_n_docs": top_n_docs,
            "top_k_chunks": top_k_chunks,
            "max_context_chunks": max_context_chunks,
            "max_context_chars": max_context_chars,
        }
        try:
            process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError):
            self._restart()
            process = self._process
            if process is None or process.stdin is None or process.stdout is None:
                raise RuntimeError("Не удалось перезапустить сервис ответов")
            process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            process.stdin.flush()

        output_lines: list[str] = []
        for line in process.stdout:
            line = line.rstrip()
            output_lines.append(line)
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue

            event_type = event.get("type")
            event_id = str(event.get("id", ""))
            if event_type == "ready":
                self._ready = True
                continue
            if event_type == "fatal":
                self._mark_dead()
                raise RuntimeError(str(event.get("message", "Не удалось запустить сервис ответов")))
            if event_id and event_id != request_id:
                continue
            if event_type == "status":
                status_callback(str(event.get("message", "Working")))
            elif event_type == "token":
                token_callback(str(event.get("token", "")))
            elif event_type == "final":
                raw_response = event.get("response")
                if isinstance(raw_response, dict):
                    return raw_response
                raise RuntimeError("Сервис ответов вернул некорректный ответ")
            elif event_type == "error":
                raise RuntimeError(str(event.get("message", "Не удалось сформировать ответ")))

        return_code = process.poll()
        self._mark_dead()
        raise RuntimeError(
            _format_process_failure(
                "Сервис ответов",
                return_code if return_code is not None else -1,
                "\n".join(output_lines),
            )
        )

    def _ensure_started(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self._restart()

    def _restart(self) -> None:
        self._mark_dead()
        self._ready = False
        self._process = subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "ask_worker.py")],
            cwd=PROJECT_ROOT,
            env=_worker_environment(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

    def _mark_dead(self) -> None:
        process = self._process
        self._process = None
        self._ready = False
        if process is None:
            return
        if process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass


def _get_ask_process() -> PersistentAskProcess:
    global _ASK_PROCESS
    if _ASK_PROCESS is None:
        _ASK_PROCESS = PersistentAskProcess()
    return _ASK_PROCESS


def shutdown_persistent_ask_process() -> None:
    global _ASK_PROCESS
    if _ASK_PROCESS is not None:
        _ASK_PROCESS.shutdown()
        _ASK_PROCESS = None


class StartupWorker(QObject):
    """Preload database/search resources and check Ollama at application startup."""

    status_changed = pyqtSignal(str)
    ollama_unavailable = pyqtSignal(str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    @pyqtSlot()
    def run(self) -> None:
        result = {
            "documents": 0,
            "ollama_running": False,
            "answer_service_ready": False,
        }
        try:
            self.status_changed.emit("Загрузка базы данных")
            settings = get_settings()
            from app.db.sqlite_manager import SQLiteManager

            manager = SQLiteManager(
                db_path=settings.sqlite_db_path,
                schema_path=PROJECT_ROOT / "app" / "db" / "schema.sql",
            )
            manager.init_schema()
            documents_count = len(manager.list_documents())
            result["documents"] = documents_count
            self.status_changed.emit(f"База данных загружена: {documents_count} документов")

            self.status_changed.emit("Проверка Ollama")
            ollama_running, ollama_message = self._check_ollama(settings.ollama_base_url)
            result["ollama_running"] = ollama_running
            if ollama_running:
                self.status_changed.emit("Ollama запущена")
            else:
                self.status_changed.emit("Ollama не запущена")
                self.ollama_unavailable.emit(ollama_message)

            _get_ask_process().warmup(status_callback=self.status_changed.emit)
            result["answer_service_ready"] = True
        except Exception as exc:
            self.error.emit(f"Ошибка подготовки приложения: {exc}")
        finally:
            self.finished.emit(result)

    @staticmethod
    def _check_ollama(base_url: str) -> tuple[bool, str]:
        try:
            import requests

            response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
            if response.ok:
                return True, ""
            return False, f"Ollama ответила с кодом {response.status_code}"
        except Exception as exc:
            return False, f"Не удалось подключиться к Ollama: {exc}"


class IndexingWorker(QObject):
    """Run indexing without blocking the main UI."""

    progress = pyqtSignal(object)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    status_changed = pyqtSignal(str)

    def __init__(
        self,
        roots: Iterable[str | Path],
        *,
        force_reindex: bool = False,
        clear_index: bool = False,
        user_settings: UserSettings | None = None,
        service_factory: Callable[[], object] | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.roots = [Path(root) for root in roots]
        self.force_reindex = force_reindex
        self.clear_index = clear_index
        self.user_settings = user_settings.copy() if user_settings is not None else UserSettings()
        self._service_factory = service_factory

    @pyqtSlot()
    def run(self) -> None:
        summary: dict[str, int] | None = None
        try:
            if self._service_factory:
                summary = self._run_in_process()
            else:
                summary = self._run_subprocess()
            self.status_changed.emit("Индексация завершена")
        except Exception as exc:
            self.error.emit(str(exc))
            if summary is None:
                summary = _default_indexing_summary()
                summary["errors"] = 1
        finally:
            self.finished.emit(summary)

    def _run_in_process(self) -> dict[str, int]:
        self.status_changed.emit("Подготовка индексации")
        service = self._service_factory()

        if self.clear_index:
            self.status_changed.emit("Очистка индекса")
            service.clear_index()

        if not self.roots:
            return _default_indexing_summary()

        self.status_changed.emit("Индексация документов")
        return service.index_directories(
            [root.resolve() for root in self.roots],
            force_reindex=self.force_reindex,
            progress_callback=self.progress.emit,
        )

    def _run_subprocess(self) -> dict[str, int]:
        if not self.roots:
            raise ValueError("No indexing directories selected")

        self.status_changed.emit("Запуск процесса индексации")
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_indexing.py"),
            *[str(root.resolve()) for root in self.roots],
            "--progress-every",
            "1",
            "--scan-progress-every",
            "1000",
            "--user-settings",
            str(PROJECT_ROOT / "data" / "user_settings.json"),
        ]
        if self.force_reindex:
            command.append("--force-reindex")
        if self.clear_index:
            command.append("--clear-index")

        env = _worker_environment()
        env["RAG_UI_PROGRESS"] = "1"
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        output_lines: list[str] = []
        summary = _default_indexing_summary()
        assert process.stdout is not None
        for line in process.stdout:
            line = line.rstrip()
            output_lines.append(line)
            if line.startswith(UI_PROGRESS_PREFIX):
                try:
                    payload = json.loads(line[len(UI_PROGRESS_PREFIX) :])
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    self.progress.emit(payload)
                    payload_summary = payload.get("summary")
                    if isinstance(payload_summary, dict):
                        for key in summary:
                            try:
                                summary[key] = int(payload_summary.get(key, summary[key]) or 0)
                            except (TypeError, ValueError):
                                pass
                continue
            self._emit_status_from_indexing_line(line)
            self._update_summary_from_indexing_line(summary, line)

        return_code = process.wait()
        output = "\n".join(output_lines)
        if return_code != 0:
            raise RuntimeError(_format_process_failure("Индексация", return_code, output))
        return summary

    def _emit_status_from_indexing_line(self, line: str) -> None:
        if "Processing file" in line:
            self.status_changed.emit(line.split("|")[-1].strip())
            return
        if "Indexing progress" in line:
            self.status_changed.emit(line.split("|")[-1].strip())

    @staticmethod
    def _update_summary_from_indexing_line(summary: dict[str, int], line: str) -> None:
        stripped = line.strip()
        mapping = {
            "Found:": "found",
            "Indexed:": "indexed",
            "Skipped unchanged:": "skipped",
            "Errors:": "errors",
            "Deleted:": "deleted",
            "New:": "new",
            "Modified:": "modified",
            "Unchanged:": "unchanged",
            "Repaired:": "repaired",
            "Config changed:": "config_changed",
            "Content skipped:": "content_skipped",
            "Forced:": "forced",
        }
        for prefix, key in mapping.items():
            if not stripped.startswith(prefix):
                continue
            try:
                summary[key] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass


class AskWorker(QObject):
    """Run retrieval and answer generation without blocking the main UI."""

    token_received = pyqtSignal(str)
    results_ready = pyqtSignal(object)
    answer_ready = pyqtSignal(str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    status_changed = pyqtSignal(str)

    def __init__(
        self,
        query: str,
        *,
        top_n_docs: int | None = None,
        top_k_chunks: int | None = None,
        max_context_chunks: int | None = None,
        max_context_chars: int | None = None,
        service_factory: Callable[[], object] | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.query = query
        self.top_n_docs = top_n_docs
        self.top_k_chunks = top_k_chunks
        self.max_context_chunks = max_context_chunks
        self.max_context_chars = max_context_chars
        self._service_factory = service_factory

    @pyqtSlot()
    def run(self) -> None:
        response = None
        try:
            if self._service_factory:
                response = self._run_in_process()
            else:
                response = self._run_subprocess()

            if isinstance(response, dict):
                self.results_ready.emit(response.get("documents", []))
                self.answer_ready.emit(str(response.get("answer", "")))
                warning = response.get("warning")
                self.status_changed.emit(str(warning) if warning else "Ответ готов")
            else:
                self.results_ready.emit(response.documents)
                self.answer_ready.emit(response.answer)
                if response.warning:
                    self.status_changed.emit(response.warning)
                else:
                    self.status_changed.emit("Ответ готов")
        except Exception as exc:
            self.error.emit(str(exc))
            self.answer_ready.emit(f"Не удалось получить ответ: {exc}")
        finally:
            self.finished.emit(response)

    def _limits(self) -> tuple[int, int, int, int]:
        app_settings = None
        if None in (
            self.top_n_docs,
            self.top_k_chunks,
            self.max_context_chunks,
            self.max_context_chars,
        ):
            app_settings = get_settings()

        top_n_docs = self.top_n_docs if self.top_n_docs is not None else app_settings.rag_top_n_docs
        top_k_chunks = self.top_k_chunks if self.top_k_chunks is not None else app_settings.rag_top_k_chunks
        max_context_chunks = (
            self.max_context_chunks if self.max_context_chunks is not None else app_settings.rag_max_context_chunks
        )
        max_context_chars = (
            self.max_context_chars if self.max_context_chars is not None else app_settings.rag_max_context_chars
        )
        return top_n_docs, top_k_chunks, max_context_chunks, max_context_chars

    def _run_in_process(self):
        self.status_changed.emit("Поиск документов")
        service = self._service_factory()
        top_n_docs, top_k_chunks, max_context_chunks, max_context_chars = self._limits()

        self.status_changed.emit("Генерация ответа")
        answer_kwargs = {
            "query": self.query,
            "top_n_docs": top_n_docs,
            "top_k_chunks": top_k_chunks,
            "max_context_chunks": max_context_chunks,
            "max_context_chars": max_context_chars,
        }
        answer_signature = inspect.signature(service.answer)
        if "token_callback" in answer_signature.parameters:
            answer_kwargs["token_callback"] = self.token_received.emit
        return service.answer(**answer_kwargs)

    def _run_subprocess(self) -> dict[str, object]:
        self.status_changed.emit("Запуск сервиса ответов")
        top_n_docs, top_k_chunks, max_context_chunks, max_context_chars = self._limits()
        return _get_ask_process().ask(
            query=self.query,
            top_n_docs=top_n_docs,
            top_k_chunks=top_k_chunks,
            max_context_chunks=max_context_chunks,
            max_context_chars=max_context_chars,
            status_callback=self.status_changed.emit,
            token_callback=self.token_received.emit,
        )
