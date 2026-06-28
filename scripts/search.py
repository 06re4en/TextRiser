"""CLI script for document-level semantic search."""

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

from app.config import get_settings
from app.db.sqlite_manager import SQLiteManager
from app.document_aggregator import DocumentAggregator
from app.document_search_service import DocumentSearchService
from app.embeddings.embedding_service import EmbeddingService
from app.logging_config import setup_logging
from app.retrieval_service import RetrievalService
from app.search.fts_search_service import FtsSearchService
from app.search.hybrid_search_service import HybridSearchService
from app.search.metadata_search_service import MetadataSearchService
from app.vector_store.chroma_manager import ChromaManager


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Search indexed documents")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=10, help="How many top documents to return")
    parser.add_argument("--top-k-chunks", type=int, default=50, help="How many top chunks to fetch before aggregation")
    parser.add_argument(
        "--mode",
        choices=["vector", "hybrid", "keyword", "metadata"],
        default="hybrid",
        help="Search mode. Default: hybrid",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON output")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser.parse_args(argv)


def _format_preview(text: str, limit: int = 220) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _safe_for_stdout(text: str) -> str:
    encoding = sys.stdout.encoding or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def _document_to_payload(document) -> dict[str, object]:
    best_chunk = getattr(document, "best_chunk", None)
    matched_chunks = getattr(document, "matched_chunks", None)
    matched_chunks_count = len(matched_chunks) if matched_chunks is not None else (1 if best_chunk is not None else 0)
    payload = {
        "document_id": document.document_id,
        "file_path": document.file_path,
        "file_name": document.file_name,
        "extension": document.extension,
        "score": document.score,
        "matched_chunks_count": matched_chunks_count,
        "best_chunk": asdict(best_chunk) if best_chunk is not None else None,
    }
    if matched_chunks is not None:
        payload["matched_chunks"] = [asdict(chunk) for chunk in matched_chunks]
    for key in ("vector_score", "keyword_score", "metadata_score", "filename_score", "matched_reason"):
        if hasattr(document, key):
            payload[key] = getattr(document, key)
    return payload


def _hit_to_payload(hit) -> dict[str, object]:
    payload = {
        "document_id": hit.document_id,
        "file_path": hit.file_path,
        "file_name": hit.file_name,
        "extension": hit.extension,
        "score": hit.score,
        "matched_fields": hit.matched_fields,
    }
    for key in ("metadata_score", "filename_score", "snippet"):
        if hasattr(hit, key):
            payload[key] = getattr(hit, key)
    return payload


def main(argv: list[str] | None = None) -> int:
    """Build dependencies, run retrieval, and print output."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    try:
        args = parse_args(argv)
        settings = get_settings()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logger = setup_logging(settings.log_dir, getattr(logging, args.log_level))

    try:
        sqlite_manager = SQLiteManager(
            db_path=settings.sqlite_db_path,
            schema_path=PROJECT_ROOT / "app" / "db" / "schema.sql",
        )
        init_schema = getattr(sqlite_manager, "init_schema", None)
        if callable(init_schema):
            init_schema()

        if args.mode in {"vector", "hybrid"}:
            chroma_manager = ChromaManager(settings.chroma_persist_dir)
            retrieval_service = RetrievalService(
                embedding_service=EmbeddingService(settings.embedding_model_name),
                chroma_manager=chroma_manager,
                logger=logger,
            )
            aggregator = DocumentAggregator(sqlite_manager=sqlite_manager, logger=logger)
            document_search_service = DocumentSearchService(
                retrieval_service=retrieval_service,
                aggregator=aggregator,
                logger=logger,
            )

        if args.mode == "vector":
            response = document_search_service.search(
                query=args.query,
                top_k_chunks=args.top_k_chunks,
                top_n_docs=args.top_k,
            )
        elif args.mode == "keyword":
            response = FtsSearchService(sqlite_manager=sqlite_manager, logger=logger).search(args.query, top_k=args.top_k)
        elif args.mode == "metadata":
            response = MetadataSearchService(sqlite_manager=sqlite_manager, logger=logger).search(
                args.query,
                top_k=args.top_k,
            )
        else:
            hybrid_search_service = HybridSearchService(
                metadata_search_service=MetadataSearchService(sqlite_manager=sqlite_manager, logger=logger),
                fts_search_service=FtsSearchService(sqlite_manager=sqlite_manager, logger=logger),
                document_search_service=document_search_service,
                sqlite_manager=sqlite_manager,
                logger=logger,
            )
            response = hybrid_search_service.search(
                query=args.query,
                top_k_docs=args.top_k,
                top_k_chunks=args.top_k_chunks,
            )
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Search failed: {exc}", file=sys.stderr)
        return 1

    if args.as_json and args.mode in {"vector", "hybrid"}:
        payload = {
            "query": response.query,
            "mode": args.mode,
            "intent": getattr(response, "intent", None),
            "total_documents": response.total_documents,
            "total_chunks": getattr(response, "total_chunks", None),
            "time_ms": response.time_ms,
            "documents": [_document_to_payload(doc) for doc in response.documents],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.as_json:
        payload = {
            "query": args.query,
            "mode": args.mode,
            "total_documents": len(response),
            "documents": [_hit_to_payload(hit) for hit in response],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.mode in {"keyword", "metadata"}:
        print(_safe_for_stdout(f"Query: {args.query}"))
        print(_safe_for_stdout(f"Mode: {args.mode}"))
        print(f"Found documents: {len(response)}")
        print()

        for rank, hit in enumerate(response, start=1):
            print(_safe_for_stdout(f"[{rank}] {hit.file_name}"))
            print(_safe_for_stdout(f"Path: {hit.file_path}"))
            print(f"Score: {hit.score:.4f}")
            print(_safe_for_stdout(f"Matched fields: {', '.join(hit.matched_fields)}"))
            snippet = getattr(hit, "snippet", None)
            if snippet:
                print(_safe_for_stdout(f'Snippet: "{_format_preview(snippet)}"'))
            print()
        return 0

    print(_safe_for_stdout(f"Query: {response.query}"))
    if hasattr(response, "intent"):
        print(_safe_for_stdout(f"Intent: {response.intent}"))
    print(f"Found documents: {response.total_documents}")
    print()

    for rank, document in enumerate(response.documents, start=1):
        print(_safe_for_stdout(f"{rank}. {document.file_name}"))
        print(_safe_for_stdout(f"   path: {document.file_path}"))
        print(f"   score: {document.score:.4f}")
        if hasattr(document, "vector_score"):
            print(f"   vector_score: {document.vector_score:.4f}")
            print(f"   keyword_score: {document.keyword_score:.4f}")
            print(f"   metadata_score: {document.metadata_score:.4f}")
            print(f"   filename_score: {document.filename_score:.4f}")
            print(_safe_for_stdout(f"   matched_reason: {document.matched_reason}"))
        best_chunk = getattr(document, "best_chunk", None)
        if best_chunk is not None:
            print(_safe_for_stdout(f'   best fragment: "{_format_preview(best_chunk.text)}"'))
        matched_chunks = getattr(document, "matched_chunks", None)
        if matched_chunks is not None:
            print(f"   matched chunks: {len(matched_chunks)}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
