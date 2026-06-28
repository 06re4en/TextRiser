"""CLI script for grounded answer generation via local LLM."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import argparse
import json
import logging
import sys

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Ask question over indexed documents using local LLM")
    parser.add_argument("query", help="User question")
    parser.add_argument("--top-k", type=int, default=None, help="How many top documents to use")
    parser.add_argument("--top-k-chunks", type=int, default=None, help="How many top chunks to fetch before aggregation")
    parser.add_argument("--max-context-chunks", type=int, default=None, help="Max chunks for LLM context")
    parser.add_argument("--max-context-chars", type=int, default=None, help="Max characters for LLM context")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON output")
    parser.add_argument(
        "--stream-json",
        action="store_true",
        help="Print newline-delimited JSON events for streamed UI output.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser.parse_args(argv)


def _safe_for_stdout(text: str) -> str:
    encoding = sys.stdout.encoding or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def _format_preview(text: str, limit: int = 220) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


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


def _print_stream_event(payload: dict[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    """Build dependencies, run answer generation, and print output."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    try:
        args = parse_args(argv)
        settings = get_settings()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logger = setup_logging(settings.log_dir, getattr(logging, args.log_level))

    top_k = args.top_k if args.top_k is not None else settings.rag_top_n_docs
    top_k_chunks = args.top_k_chunks if args.top_k_chunks is not None else settings.rag_top_k_chunks
    max_context_chunks = (
        args.max_context_chunks if args.max_context_chunks is not None else settings.rag_max_context_chunks
    )
    max_context_chars = args.max_context_chars if args.max_context_chars is not None else settings.rag_max_context_chars

    try:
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
        context_builder = ContextBuilder(logger=logger)
        prompt_builder = PromptBuilder(response_language=settings.rag_response_language)

        if settings.llm_backend.lower() != "ollama":
            raise RuntimeError(f"Unsupported LLM_BACKEND: {settings.llm_backend}")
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
        hybrid_search_service = HybridSearchService(
            metadata_search_service=MetadataSearchService(sqlite_manager=sqlite_manager, logger=logger),
            fts_search_service=FtsSearchService(sqlite_manager=sqlite_manager, logger=logger),
            document_search_service=document_search_service,
            sqlite_manager=sqlite_manager,
            logger=logger,
            query_analyzer=QueryAnalyzer(llm_service=llm_service),
        )

        answer_service = AnswerGenerationService(
            document_search_service=hybrid_search_service,
            context_builder=context_builder,
            prompt_builder=prompt_builder,
            llm_service=llm_service,
            logger=logger,
            llm_temperature=settings.llm_temperature,
            llm_max_tokens=settings.llm_max_tokens,
        )
        if args.stream_json:
            _print_stream_event({"type": "status", "message": "searching"})

        def token_callback(token: str) -> None:
            _print_stream_event({"type": "token", "token": token})

        response = answer_service.answer(
            query=args.query,
            top_n_docs=top_k,
            top_k_chunks=top_k_chunks,
            max_context_chunks=max_context_chunks,
            max_context_chars=max_context_chars,
            token_callback=token_callback if args.stream_json else None,
        )
    except ValueError as exc:
        if "args" in locals() and getattr(args, "stream_json", False):
            _print_stream_event({"type": "error", "message": f"Input error: {exc}"})
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if "args" in locals() and getattr(args, "stream_json", False):
            _print_stream_event({"type": "error", "message": f"Answer generation failed: {exc}"})
        print(f"Answer generation failed: {exc}", file=sys.stderr)
        return 1

    if args.stream_json:
        _print_stream_event({"type": "final", "response": _response_to_payload(response)})
        return 0

    if args.as_json:
        payload = _response_to_payload(response)
        try:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        except (TypeError, ValueError) as exc:
            print(f"JSON serialization error: {exc}", file=sys.stderr)
            return 1
        return 0

    print(_safe_for_stdout(f"Query: {response.query}"))
    print(_safe_for_stdout(f"Answer: {response.answer}"))
    if response.warning:
        print(_safe_for_stdout(f"Warning: {response.warning}"))
    print()
    print(f"Found documents: {response.total_documents}")
    print(f"Used context chunks: {response.total_chunks_used}")
    print(f"Model: {response.model_name or 'fallback'}")
    print()

    for rank, document in enumerate(response.documents, start=1):
        print(_safe_for_stdout(f"[{rank}] {document.file_name}"))
        print(_safe_for_stdout(f"Path: {document.file_path}"))
        print(f"Score: {document.score:.4f}")
        best_chunk = getattr(document, "best_chunk", None)
        if hasattr(document, "matched_reason"):
            print(_safe_for_stdout(f"Reason: {document.matched_reason}"))
        if best_chunk is not None:
            print(_safe_for_stdout(f'Best fragment: "{_format_preview(best_chunk.text)}"'))
        print()

    print(f"Timing (ms): search={response.search_time_ms:.2f}, generation={response.generation_time_ms:.2f}, total={response.total_time_ms:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
