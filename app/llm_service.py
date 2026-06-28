"""Local LLM backend abstraction and Ollama implementation."""

from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Iterable, Iterator, Literal, Protocol

import requests

from app.models import LLMGenerationResult


class BaseLLMService(Protocol):
    """Interface for local LLM generation services."""

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        """Generate text response for prompt."""

    def stream_generate(self, prompt: str, temperature: float, max_tokens: int) -> Iterator[str]:
        """Generate text response token-by-token."""


class LLMServiceError(RuntimeError):
    """Domain-level LLM service error."""


class OllamaLLMService:
    """Ollama-backed local LLM service."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        request_timeout_sec: int,
        logger: logging.Logger,
        ollama_num_gpu: int | None = None,
        ollama_main_gpu: int | None = None,
        ollama_num_thread: int | None = None,
        ollama_keep_alive: str | int | None = -1,
        ollama_num_ctx: int | None = None,
        ollama_num_batch: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.request_timeout_sec = request_timeout_sec
        self.logger = logger
        self.ollama_num_gpu = ollama_num_gpu
        self.ollama_main_gpu = ollama_main_gpu
        self.ollama_num_thread = ollama_num_thread
        self.ollama_keep_alive = ollama_keep_alive
        self.ollama_num_ctx = ollama_num_ctx
        self.ollama_num_batch = ollama_num_batch

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        """Generate answer text from Ollama HTTP API."""
        self._validate_generation_input(prompt, max_tokens)

        started = perf_counter()
        self.logger.info(
            "LLM request started | backend=ollama model=%s num_gpu=%s main_gpu=%s num_thread=%s",
            self.model_name,
            self._option_value(self.ollama_num_gpu),
            self._option_value(self.ollama_main_gpu),
            self._option_value(self.ollama_num_thread),
        )
        try:
            response = self._post_generate(
                self._build_payload(prompt, temperature, max_tokens, stream=False),
                stream=False,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            self.logger.exception("LLM request timeout | model=%s", self.model_name)
            raise LLMServiceError("LLM request timed out") from exc
        except requests.RequestException as exc:
            self.logger.exception("LLM request failed | model=%s", self.model_name)
            raise LLMServiceError(f"LLM backend request failed: {exc}") from exc
        except ValueError as exc:
            self.logger.exception("LLM response parse failed | model=%s", self.model_name)
            raise LLMServiceError("LLM backend returned invalid JSON") from exc

        text = str(payload.get("response", "")).strip()
        if not text:
            self.logger.error("LLM response is empty | model=%s", self.model_name)
            raise LLMServiceError("LLM backend returned empty response")

        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.info("LLM request finished | model=%s duration_ms=%.2f", self.model_name, elapsed_ms)
        return LLMGenerationResult(
            text=text,
            model_name=str(payload.get("model", self.model_name)),
            prompt_tokens_estimate=self._safe_int(payload.get("prompt_eval_count")),
            completion_tokens_estimate=self._safe_int(payload.get("eval_count")),
            finish_reason=self._safe_str(payload.get("done_reason")),
        )

    def stream_generate(self, prompt: str, temperature: float, max_tokens: int) -> Iterator[str]:
        """Generate answer text from Ollama streaming HTTP API."""
        self._validate_generation_input(prompt, max_tokens)
        started = perf_counter()
        self.logger.info(
            "LLM stream request started | backend=ollama model=%s num_gpu=%s main_gpu=%s num_thread=%s",
            self.model_name,
            self._option_value(self.ollama_num_gpu),
            self._option_value(self.ollama_main_gpu),
            self._option_value(self.ollama_num_thread),
        )
        saw_token = False

        response = None
        try:
            response = self._post_generate(
                self._build_payload(prompt, temperature, max_tokens, stream=True),
                stream=True,
            )
            response.raise_for_status()

            for payload in parse_ollama_stream_lines(response.iter_lines(decode_unicode=True)):
                if payload.get("error"):
                    raise LLMServiceError(f"LLM backend stream error: {payload['error']}")
                token = str(payload.get("response", ""))
                if token:
                    saw_token = True
                    yield token
                if payload.get("done") is True:
                    break
        except requests.Timeout as exc:
            self.logger.exception("LLM stream request timeout | model=%s", self.model_name)
            raise LLMServiceError("LLM request timed out") from exc
        except requests.RequestException as exc:
            self.logger.exception("LLM stream request failed | model=%s", self.model_name)
            raise LLMServiceError(f"LLM backend request failed: {exc}") from exc
        except ValueError as exc:
            self.logger.exception("LLM stream response parse failed | model=%s", self.model_name)
            raise LLMServiceError("LLM backend returned invalid streaming JSON") from exc
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

        if not saw_token:
            self.logger.error("LLM stream response is empty | model=%s", self.model_name)
            raise LLMServiceError("LLM backend returned empty response")

        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.info("LLM stream request finished | model=%s duration_ms=%.2f", self.model_name, elapsed_ms)

    def preload(self) -> None:
        """Ask Ollama to load and keep the configured model in memory."""
        try:
            payload: dict[str, object] = {
                "model": self.model_name,
                "prompt": "",
            }
            if self.ollama_keep_alive is not None:
                payload["keep_alive"] = self.ollama_keep_alive
            response = self._post_generate(payload, stream=False)
            response.raise_for_status()
        except requests.Timeout as exc:
            self.logger.warning("LLM preload timeout | model=%s", self.model_name)
            raise LLMServiceError("LLM preload timed out") from exc
        except requests.RequestException as exc:
            self.logger.warning("LLM preload failed | model=%s error=%s", self.model_name, exc)
            raise LLMServiceError(f"LLM preload failed: {exc}") from exc

    def unload(self) -> None:
        """Ask Ollama to unload the configured model from memory."""
        try:
            payload: dict[str, object] = {
                "model": self.model_name,
                "prompt": "",
                "stream": False,
                "keep_alive": 0,
            }
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=min(max(self.request_timeout_sec, 1), 10),
                stream=False,
            )
            response.raise_for_status()
            self.logger.info("LLM model unloaded | model=%s", self.model_name)
        except requests.Timeout as exc:
            self.logger.warning("LLM unload timeout | model=%s", self.model_name)
            raise LLMServiceError("LLM unload timed out") from exc
        except requests.RequestException as exc:
            self.logger.warning("LLM unload failed | model=%s error=%s", self.model_name, exc)
            raise LLMServiceError(f"LLM unload failed: {exc}") from exc

    def _validate_generation_input(self, prompt: str, max_tokens: int) -> None:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than 0")
        if self.request_timeout_sec <= 0:
            raise ValueError("request_timeout_sec must be greater than 0")

    def _build_payload(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        *,
        stream: bool,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": stream,
            "options": self._build_options(temperature, max_tokens),
        }
        if self.ollama_keep_alive is not None:
            payload["keep_alive"] = self.ollama_keep_alive
        return payload

    def _post_generate(self, payload: dict[str, object], *, stream: bool) -> requests.Response:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.request_timeout_sec,
            stream=stream,
        )
        if response.status_code == 400 and "keep_alive" in payload:
            retry_payload = dict(payload)
            retry_payload.pop("keep_alive", None)
            self.logger.warning(
                "Ollama rejected keep_alive; retrying without it | model=%s",
                self.model_name,
            )
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=retry_payload,
                timeout=self.request_timeout_sec,
                stream=stream,
            )
        return response

    def _build_options(self, temperature: float, max_tokens: int) -> dict[str, int | float]:
        options: dict[str, int | float] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if self.ollama_num_gpu is not None:
            options["num_gpu"] = self.ollama_num_gpu
        if self.ollama_main_gpu is not None:
            options["main_gpu"] = self.ollama_main_gpu
        if self.ollama_num_thread is not None and self.ollama_num_thread > 0:
            options["num_thread"] = self.ollama_num_thread
        if self.ollama_num_ctx is not None:
            options["num_ctx"] = self.ollama_num_ctx
        if self.ollama_num_batch is not None:
            options["num_batch"] = self.ollama_num_batch
        return options

    @staticmethod
    def _option_value(value: object) -> object | Literal["auto"]:
        return "auto" if value is None else value

    @staticmethod
    def _safe_int(value: object) -> int | None:
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_str(value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None


def parse_ollama_stream_lines(lines: Iterable[bytes | str]) -> Iterator[dict[str, object]]:
    """Parse newline-delimited Ollama streaming JSON payloads."""
    for line in lines:
        if isinstance(line, bytes):
            text = line.decode("utf-8", errors="replace").strip()
        else:
            text = line.strip()
        if not text:
            continue
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("streaming JSON line must be an object")
        yield payload
