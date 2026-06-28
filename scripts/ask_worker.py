"""Persistent question-answer worker for the desktop UI.

The process reads JSON commands from stdin and writes newline-delimited JSON
events to stdout. Heavy ML dependencies stay isolated from the PyQt process.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import logging
import os
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_generation_service import AnswerGenerationService
from app.config import get_settings
from app.context_builder import ContextBuilder
from app.db.sqlite_manager import SQLiteManager
from app.document_aggregator import DocumentAggregator
from app.document_search_service import DocumentSearchService
from app.embeddings.embedding_service import EmbeddingService
from app.llm_service import OllamaLLMService
from app.logging_config import setup_logging
from app.prompt_builder import PromptBuilder
from app.retrieval_service import RetrievalService
from app.search.fts_search_service import FtsSearchService
from app.search.hybrid_search_service import HybridSearchService
from app.search.metadata_search_service import MetadataSearchService
from app.search.query_analyzer import QueryAnalyzer
from app.vector_store.chroma_manager import ChromaManager


def _emit(payload: dict[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _response_to_payload(response) -> dict[str, object]:
    return {
        "query": response.query,
        "answer": response.answer,
        "warning": response.warning,
        "model_name": response.model_name,
        "total_documents": response.total_documents,
        "total_chunks_used": response.total_chunks_used,
        "search_time_ms": response.search_time_ms,
        "generation_time_ms": response.generation_time_ms,
        "total_time_ms": response.total_time_ms,
        "documents": [_document_to_payload(doc) for doc in response.documents],
        "used_chunks": [asdict(chunk) for chunk in response.used_chunks],
    }


def _document_to_payload(doc) -> dict[str, object]:
    best_chunk = getattr(doc, "best_chunk", None)
    matched_chunks = getattr(doc, "matched_chunks", None)
    matched_chunks_count = len(matched_chunks) if matched_chunks is not None else (1 if best_chunk is not None else 0)
    payload = {
        "document_id": doc.document_id,
        "file_path": doc.file_path,
        "file_name": doc.file_name,
        "extension": doc.extension,
        "score": doc.score,
        "best_chunk": asdict(best_chunk) if best_chunk is not None else None,
        "matched_chunks_count": matched_chunks_count,
    }
    for key in ("vector_score", "keyword_score", "metadata_score", "filename_score", "matched_reason"):
        if hasattr(doc, key):
            payload[key] = getattr(doc, key)
    return payload


def _build_answer_service() -> AnswerGenerationService:
    settings = get_settings()
    logger = setup_logging(settings.log_dir, logging.INFO)

    chroma_manager = ChromaManager(settings.chroma_persist_dir)
    retrieval_service = RetrievalService(
        embedding_service=EmbeddingService(settings.embedding_model_name),
        chroma_manager=chroma_manager,
        logger=logger,
    )
    sqlite_manager = SQLiteManager(
        db_path=settings.sqlite_db_path,
        schema_path=PROJECT_ROOT / "app" / "db" / "schema.sql",
    )
    sqlite_manager.init_schema()
    aggregator = DocumentAggregator(sqlite_manager=sqlite_manager, logger=logger)
    document_search_service = DocumentSearchService(
        retrieval_service=retrieval_service,
        aggregator=aggregator,
        logger=logger,
    )
    if settings.llm_backend.lower() != "ollama":
        raise RuntimeError(f"Неподдерживаемый LLM_BACKEND: {settings.llm_backend}")
    llm_service = OllamaLLMService(
        base_url=settings.ollama_base_url,
        model_name=settings.llm_model_name,
        request_timeout_sec=settings.llm_request_timeout_sec,
        logger=logger,
        ollama_num_gpu=settings.ollama_num_gpu,
        ollama_main_gpu=settings.ollama_main_gpu,
        ollama_num_thread=settings.ollama_num_thread,
        ollama_keep_alive=settings.ollama_keep_alive,
        ollama_num_ctx=settings.ollama_num_ctx,
        ollama_num_batch=settings.ollama_num_batch,
    )
    try:
        llm_service.preload()
    except Exception as exc:
        logger.warning("Ollama preload skipped: %s", exc)

    hybrid_search_service = HybridSearchService(
        metadata_search_service=MetadataSearchService(sqlite_manager=sqlite_manager, logger=logger),
        fts_search_service=FtsSearchService(sqlite_manager=sqlite_manager, logger=logger),
        document_search_service=document_search_service,
        sqlite_manager=sqlite_manager,
        logger=logger,
        query_analyzer=QueryAnalyzer(llm_service=llm_service),
    )

    return AnswerGenerationService(
        document_search_service=hybrid_search_service,
        context_builder=ContextBuilder(logger=logger),
        prompt_builder=PromptBuilder(response_language=settings.rag_response_language),
        llm_service=llm_service,
        logger=logger,
        llm_temperature=settings.llm_temperature,
        llm_max_tokens=settings.llm_max_tokens,
    )


def _handle_ask(service: AnswerGenerationService, command: dict[str, object]) -> None:
    request_id = str(command.get("id", ""))
    query = str(command.get("query", ""))
    _emit({"type": "status", "id": request_id, "message": "Поиск документов"})

    def token_callback(token: str) -> None:
        _emit({"type": "token", "id": request_id, "token": token})

    response = service.answer(
        query=query,
        top_n_docs=int(command.get("top_n_docs", 3)),
        top_k_chunks=int(command.get("top_k_chunks", 20)),
        max_context_chunks=int(command.get("max_context_chunks", 8)),
        max_context_chars=int(command.get("max_context_chars", 12000)),
        token_callback=token_callback,
    )
    _emit({"type": "final", "id": request_id, "response": _response_to_payload(response)})


def _shutdown_service(service: AnswerGenerationService) -> None:
    unload = getattr(service.llm_service, "unload", None)
    if callable(unload):
        try:
            unload()
        except Exception as exc:
            _emit({"type": "status", "message": f"Не удалось выгрузить модель Ollama: {exc}"})


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    try:
        service = _build_answer_service()
    except Exception as exc:
        _emit({"type": "fatal", "message": f"Не удалось запустить сервис ответов: {exc}"})
        return 1

    _emit({"type": "ready"})
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            command = json.loads(raw_line)
            if not isinstance(command, dict):
                raise ValueError("command must be a JSON object")
            command_type = str(command.get("type", "ask"))
            if command_type == "shutdown":
                _shutdown_service(service)
                _emit({"type": "shutdown"})
                return 0
            if command_type != "ask":
                raise ValueError(f"unsupported command type: {command_type}")
            _handle_ask(service, command)
        except Exception as exc:
            request_id = ""
            if "command" in locals() and isinstance(command, dict):
                request_id = str(command.get("id", ""))
            _emit({"type": "error", "id": request_id, "message": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
