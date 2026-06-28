from __future__ import annotations

import requests

from app.llm_service import LLMServiceError, OllamaLLMService, parse_ollama_stream_lines


class FakeResponse:
    def __init__(self, payload: dict[str, object] | None = None, status_code: int = 200):
        self._payload = payload or {}
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, object]:
        return self._payload


class FakeStreamResponse(FakeResponse):
    def __init__(self, lines: list[str], status_code: int = 200):
        super().__init__({}, status_code)
        self._lines = lines

    def iter_lines(self, decode_unicode: bool = False):
        _ = decode_unicode
        return iter(self._lines)


def test_ollama_llm_service_parses_response(monkeypatch, test_logger):
    def fake_post(*args, **kwargs):
        _ = args
        _ = kwargs
        return FakeResponse(
            {
                "model": "qwen2.5:7b-instruct",
                "response": "Краткий ответ",
                "prompt_eval_count": 123,
                "eval_count": 45,
                "done_reason": "stop",
            }
        )

    monkeypatch.setattr("app.llm_service.requests.post", fake_post)
    service = OllamaLLMService(
        base_url="http://localhost:11434",
        model_name="qwen2.5:7b-instruct",
        request_timeout_sec=10,
        logger=test_logger,
    )

    result = service.generate("hello", temperature=0.2, max_tokens=128)

    assert result.text == "Краткий ответ"
    assert result.model_name == "qwen2.5:7b-instruct"
    assert result.prompt_tokens_estimate == 123
    assert result.completion_tokens_estimate == 45
    assert result.finish_reason == "stop"


def test_ollama_llm_service_timeout(monkeypatch, test_logger):
    def fake_post(*args, **kwargs):
        _ = args
        _ = kwargs
        raise requests.Timeout("timeout")

    monkeypatch.setattr("app.llm_service.requests.post", fake_post)
    service = OllamaLLMService(
        base_url="http://localhost:11434",
        model_name="qwen2.5:7b-instruct",
        request_timeout_sec=10,
        logger=test_logger,
    )

    try:
        service.generate("hello", temperature=0.2, max_tokens=128)
    except LLMServiceError as exc:
        assert "timed out" in str(exc)
    else:
        raise AssertionError("LLMServiceError expected for timeout")


def test_ollama_llm_service_empty_response(monkeypatch, test_logger):
    def fake_post(*args, **kwargs):
        _ = args
        _ = kwargs
        return FakeResponse({"model": "qwen2.5:7b-instruct", "response": ""})

    monkeypatch.setattr("app.llm_service.requests.post", fake_post)
    service = OllamaLLMService(
        base_url="http://localhost:11434",
        model_name="qwen2.5:7b-instruct",
        request_timeout_sec=10,
        logger=test_logger,
    )

    try:
        service.generate("hello", temperature=0.2, max_tokens=128)
    except LLMServiceError as exc:
        assert "empty response" in str(exc)
    else:
        raise AssertionError("LLMServiceError expected for empty response")


def test_ollama_llm_service_sends_gpu_options(monkeypatch, test_logger):
    captured_payload: dict[str, object] = {}

    def fake_post(*args, **kwargs):
        _ = args
        captured_payload.update(kwargs.get("json", {}))
        return FakeResponse({"model": "qwen2.5:7b-instruct", "response": "ok"})

    monkeypatch.setattr("app.llm_service.requests.post", fake_post)
    service = OllamaLLMService(
        base_url="http://localhost:11434",
        model_name="qwen2.5:7b-instruct",
        request_timeout_sec=10,
        logger=test_logger,
        ollama_num_gpu=1,
        ollama_main_gpu=0,
        ollama_num_thread=8,
    )

    _ = service.generate("hello", temperature=0.2, max_tokens=128)
    options = captured_payload["options"]

    assert options["num_gpu"] == 1
    assert options["main_gpu"] == 0
    assert options["num_thread"] == 8


def test_ollama_llm_service_retries_without_keep_alive_on_bad_request(monkeypatch, test_logger):
    captured_payloads: list[dict[str, object]] = []

    def fake_post(*args, **kwargs):
        _ = args
        captured_payloads.append(kwargs.get("json", {}))
        if len(captured_payloads) == 1:
            return FakeResponse({"error": "bad keep_alive"}, status_code=400)
        return FakeResponse({"model": "qwen2.5:7b-instruct", "response": "ok"})

    monkeypatch.setattr("app.llm_service.requests.post", fake_post)
    service = OllamaLLMService(
        base_url="http://localhost:11434",
        model_name="qwen2.5:7b-instruct",
        request_timeout_sec=10,
        logger=test_logger,
        ollama_keep_alive=-1,
    )

    result = service.generate("hello", temperature=0.2, max_tokens=128)

    assert result.text == "ok"
    assert captured_payloads[0]["keep_alive"] == -1
    assert "keep_alive" not in captured_payloads[1]


def test_parse_ollama_stream_lines_parses_json_lines():
    payloads = list(
        parse_ollama_stream_lines(
            [
                b'{"response":"Hel","done":false}',
                '{"response":"lo","done":true}',
                "",
            ]
        )
    )

    assert payloads == [
        {"response": "Hel", "done": False},
        {"response": "lo", "done": True},
    ]


def test_parse_ollama_stream_lines_rejects_invalid_json():
    try:
        list(parse_ollama_stream_lines(["not-json"]))
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError expected for invalid stream JSON")


def test_ollama_llm_service_stream_generate(monkeypatch, test_logger):
    captured_payload: dict[str, object] = {}

    def fake_post(*args, **kwargs):
        _ = args
        captured_payload.update(kwargs)
        return FakeStreamResponse(
            [
                '{"response":"Hel","done":false}',
                '{"response":"lo","done":true}',
            ]
        )

    monkeypatch.setattr("app.llm_service.requests.post", fake_post)
    service = OllamaLLMService(
        base_url="http://localhost:11434",
        model_name="qwen2.5:7b-instruct",
        request_timeout_sec=10,
        logger=test_logger,
    )

    result = "".join(service.stream_generate("hello", temperature=0.2, max_tokens=128))

    assert result == "Hello"
    assert captured_payload["stream"] is True
    assert captured_payload["json"]["stream"] is True
