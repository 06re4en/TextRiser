"""End-to-end service for grounded answer generation."""

from __future__ import annotations

import json
import logging
import inspect
import re
from time import perf_counter
from typing import Callable

from app.context_builder import ContextBuilder
from app.document_search_service import DocumentSearchService
from app.llm_service import BaseLLMService
from app.models import AnswerResponse, DocumentResult, DocumentSearchResponse, LLMGenerationResult
from app.prompt_builder import PromptBuilder
from app.search.query_intent import QueryIntent, detect_query_intent

_MULTISPACE_RE = re.compile(r"\s+")


class AnswerGenerationService:
    """Orchestrates retrieval, context construction, prompting, and generation."""

    def __init__(
        self,
        document_search_service: DocumentSearchService,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        llm_service: BaseLLMService,
        logger: logging.Logger,
        llm_temperature: float = 0.2,
        llm_max_tokens: int = 384,
        enable_llm_reranking: bool = True,
        llm_rerank_max_documents: int = 10,
        llm_rerank_max_tokens: int = 256,
    ):
        self.document_search_service = document_search_service
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.llm_service = llm_service
        self.logger = logger
        self.llm_temperature = llm_temperature
        self.llm_max_tokens = llm_max_tokens
        self.enable_llm_reranking = enable_llm_reranking
        self.llm_rerank_max_documents = llm_rerank_max_documents
        self.llm_rerank_max_tokens = llm_rerank_max_tokens

    def answer(
        self,
        query: str,
        top_n_docs: int = 3,
        top_k_chunks: int = 20,
        max_context_chunks: int = 8,
        max_context_chars: int = 12000,
        token_callback: Callable[[str], None] | None = None,
    ) -> AnswerResponse:
        """Generate grounded answer from indexed local documents."""
        total_started = perf_counter()
        self.logger.info("Answer generation started")

        normalized_query = self._normalize_query(query)
        self.logger.info('Query validated | query="%s"', normalized_query)
        self._validate_limits(
            top_n_docs=top_n_docs,
            top_k_chunks=top_k_chunks,
            max_context_chunks=max_context_chunks,
            max_context_chars=max_context_chars,
        )

        self.logger.info("Document search started")
        search_response = self._run_document_search(
            query=normalized_query,
            top_n_docs=top_n_docs,
            top_k_chunks=top_k_chunks,
        )
        search_time_ms = search_response.time_ms
        self.logger.info("Document search finished | documents=%s", search_response.total_documents)

        if not search_response.documents:
            answer = self.prompt_builder.build_no_results_message(normalized_query)
            total_time_ms = (perf_counter() - total_started) * 1000
            self.logger.info("Answer generation finished (no results) | total_ms=%.2f", total_time_ms)
            return AnswerResponse(
                query=normalized_query,
                answer=answer,
                total_documents=0,
                total_chunks_used=0,
                documents=[],
                used_chunks=[],
                model_name=None,
                search_time_ms=search_time_ms,
                generation_time_ms=0.0,
                total_time_ms=total_time_ms,
            )

        intent = str(getattr(search_response, "intent", detect_query_intent(normalized_query).value))
        search_response, rerank_model_name, rerank_time_ms = self._rerank_search_response(
            query=normalized_query,
            search_response=search_response,
            intent=intent,
        )

        if self._is_file_lookup_intent(intent):
            answer = self._build_file_lookup_answer(search_response.documents)
            total_time_ms = (perf_counter() - total_started) * 1000
            self.logger.info(
                "Answer generation finished (lookup without LLM) | intent=%s total_ms=%.2f",
                intent,
                total_time_ms,
            )
            return AnswerResponse(
                query=normalized_query,
                answer=answer,
                total_documents=search_response.total_documents,
                total_chunks_used=0,
                documents=search_response.documents,
                used_chunks=[],
                model_name=rerank_model_name,
                search_time_ms=search_time_ms,
                generation_time_ms=rerank_time_ms,
                total_time_ms=total_time_ms,
            )

        context_search_response = self._to_context_search_response(search_response)
        self.logger.info("Context build started")
        context_chunks = self.context_builder.build(
            search_response=context_search_response,
            max_context_chunks=max_context_chunks,
            max_context_chars=max_context_chars,
        )
        self.logger.info("Context build finished | chunks=%s", len(context_chunks))

        if not context_chunks:
            warning = "Context is empty after filtering; fallback answer used."
            self.logger.warning("Fallback used | reason=context_empty")
            answer = self.prompt_builder.build_fallback_answer(normalized_query, context_search_response.documents)
            total_time_ms = (perf_counter() - total_started) * 1000
            self.logger.info("Answer generation finished | total_ms=%.2f", total_time_ms)
            return AnswerResponse(
                query=normalized_query,
                answer=answer,
                total_documents=search_response.total_documents,
                total_chunks_used=0,
                documents=search_response.documents,
                used_chunks=[],
                model_name=None,
                search_time_ms=search_time_ms,
                generation_time_ms=rerank_time_ms,
                total_time_ms=total_time_ms,
                warning=warning,
            )

        self.logger.info("Prompt build started")
        prompt = self.prompt_builder.build_answer_prompt(query=normalized_query, context_chunks=context_chunks)
        self.logger.info("Prompt build finished")

        generation_started = perf_counter()
        self.logger.info("LLM generation started")
        try:
            generation_result = self._generate_llm_response(prompt=prompt, token_callback=token_callback)
        except Exception as exc:
            generation_time_ms = (perf_counter() - generation_started) * 1000 + rerank_time_ms
            warning = f"LLM generation failed: {exc}"
            self.logger.warning("Fallback used | reason=llm_error error=%s", exc)
            answer = self.prompt_builder.build_fallback_answer(normalized_query, context_search_response.documents)
            total_time_ms = (perf_counter() - total_started) * 1000
            self.logger.info("Answer generation finished | total_ms=%.2f", total_time_ms)
            return AnswerResponse(
                query=normalized_query,
                answer=answer,
                total_documents=search_response.total_documents,
                total_chunks_used=len(context_chunks),
                documents=search_response.documents,
                used_chunks=context_chunks,
                model_name=None,
                search_time_ms=search_time_ms,
                generation_time_ms=generation_time_ms,
                total_time_ms=total_time_ms,
                warning=warning,
            )

        generation_time_ms = (perf_counter() - generation_started) * 1000 + rerank_time_ms
        self.logger.info("LLM generation finished | model=%s", generation_result.model_name)

        total_time_ms = (perf_counter() - total_started) * 1000
        self.logger.info("Answer generation finished | total_ms=%.2f", total_time_ms)
        return AnswerResponse(
            query=normalized_query,
            answer=generation_result.text,
            total_documents=search_response.total_documents,
            total_chunks_used=len(context_chunks),
            documents=search_response.documents,
            used_chunks=context_chunks,
            model_name=generation_result.model_name,
            search_time_ms=search_time_ms,
            generation_time_ms=generation_time_ms,
            total_time_ms=total_time_ms,
        )

    @staticmethod
    def _normalize_query(query: str) -> str:
        if query is None:
            raise ValueError("query must not be empty")
        normalized = _MULTISPACE_RE.sub(" ", query.strip())
        if not normalized:
            raise ValueError("query must not be empty")
        return normalized

    @staticmethod
    def _validate_limits(
        *,
        top_n_docs: int,
        top_k_chunks: int,
        max_context_chunks: int,
        max_context_chars: int,
    ) -> None:
        if top_n_docs <= 0:
            raise ValueError("top_n_docs must be greater than 0")
        if top_k_chunks <= 0:
            raise ValueError("top_k_chunks must be greater than 0")
        if max_context_chunks <= 0:
            raise ValueError("max_context_chunks must be greater than 0")
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than 0")

    def _run_document_search(self, *, query: str, top_n_docs: int, top_k_chunks: int):
        search = self.document_search_service.search
        parameters = inspect.signature(search).parameters
        if "top_k_docs" in parameters:
            kwargs: dict[str, object] = {
                "query": query,
                "top_k_docs": top_n_docs,
                "top_k_chunks": top_k_chunks,
            }
            if "use_llm" in parameters:
                kwargs["use_llm"] = True
            return search(**kwargs)

        return search(query=query, top_k_chunks=top_k_chunks, top_n_docs=top_n_docs)

    @staticmethod
    def _is_file_lookup_intent(intent: str) -> bool:
        return intent in {
            QueryIntent.FILENAME_LOOKUP.value,
            QueryIntent.AUTHOR_LOOKUP.value,
            QueryIntent.SPECIFIC_FILE_LOOKUP.value,
        }

    def _rerank_search_response(self, *, query: str, search_response, intent: str):
        documents = list(getattr(search_response, "documents", []) or [])
        if not self.enable_llm_reranking or len(documents) <= 1:
            return search_response, None, 0.0
        if self.llm_rerank_max_documents <= 1:
            return search_response, None, 0.0

        candidate_window = documents[: self.llm_rerank_max_documents]
        rerank_candidates, deferred_candidates = self._split_rerank_candidates(candidate_window, intent)
        if intent in {QueryIntent.SEMANTIC_SEARCH.value, QueryIntent.QA_OVER_DOCUMENTS.value} and rerank_candidates:
            search_response.documents = rerank_candidates + deferred_candidates + documents[len(candidate_window) :]
        if len(rerank_candidates) <= 1:
            if deferred_candidates:
                self.logger.info(
                    "LLM reranking skipped | rankable_documents=%s deferred_documents=%s intent=%s",
                    len(rerank_candidates),
                    len(deferred_candidates),
                    intent,
                )
            return search_response, None, 0.0

        prompt = self._build_rerank_prompt(query=query, documents=rerank_candidates)
        started = perf_counter()
        self.logger.info("LLM reranking started | documents=%s", len(rerank_candidates))
        try:
            result = self.llm_service.generate(
                prompt=prompt,
                temperature=0.0,
                max_tokens=self.llm_rerank_max_tokens,
            )
            ordered_ids = self._parse_rerank_document_ids(
                result.text,
                {int(self._value(document, "document_id", -1)) for document in rerank_candidates},
            )
            if not ordered_ids:
                raise ValueError("LLM reranker returned no valid document ids")

            by_id = {int(self._value(document, "document_id")): document for document in rerank_candidates}
            ordered_documents = [by_id[document_id] for document_id in ordered_ids if document_id in by_id]
            ordered_set = {int(self._value(document, "document_id")) for document in ordered_documents}
            ordered_documents.extend(
                document
                for document in rerank_candidates
                if int(self._value(document, "document_id")) not in ordered_set
            )
            ordered_documents.extend(deferred_candidates)
            ordered_documents.extend(documents[len(candidate_window) :])
            search_response.documents = ordered_documents

            elapsed_ms = (perf_counter() - started) * 1000
            self.logger.info(
                "LLM reranking finished | model=%s time_ms=%.2f order=%s",
                result.model_name,
                elapsed_ms,
                ordered_ids,
            )
            return search_response, result.model_name, elapsed_ms
        except Exception as exc:
            elapsed_ms = (perf_counter() - started) * 1000
            self.logger.warning(
                "LLM reranking skipped, keeping score order | error=%s time_ms=%.2f",
                exc,
                elapsed_ms,
            )
            return search_response, None, elapsed_ms

    def _split_rerank_candidates(self, documents: list[object], intent: str) -> tuple[list[object], list[object]]:
        if intent not in {QueryIntent.SEMANTIC_SEARCH.value, QueryIntent.QA_OVER_DOCUMENTS.value}:
            return documents, []

        rankable: list[object] = []
        deferred: list[object] = []
        for document in documents:
            if self._value(document, "best_chunk", None) is None:
                deferred.append(document)
            else:
                rankable.append(document)
        return rankable, deferred

    def _build_rerank_prompt(self, *, query: str, documents: list[object]) -> str:
        document_blocks = "\n".join(self._format_rerank_document(index + 1, document) for index, document in enumerate(documents))
        return (
            "Ты ранжировщик результатов локального поиска документов.\n"
            "Твоя задача: отсортировать уже найденные документы по полезности для запроса пользователя.\n"
            "Оцени смысл запроса, имя файла, путь, причину совпадения, score и лучший фрагмент.\n"
            "Не добавляй документов, которых нет в списке.\n"
            "Верни только JSON-массив document_id в порядке от наиболее подходящего к наименее подходящему.\n"
            "Без пояснений, markdown и текста вокруг JSON.\n"
            f"\nЗапрос:\n{query}\n"
            f"\nДокументы:\n{document_blocks}\n"
            "\nОтвет:"
        )

    def _format_rerank_document(self, index: int, document: object) -> str:
        best_chunk = self._value(document, "best_chunk", None)
        fragment = self._format_preview(str(self._value(best_chunk, "text", "")), limit=700)
        score_parts = [
            f"score={float(self._value(document, 'score', 0.0)):.4f}",
        ]
        for key in ("vector_score", "keyword_score", "metadata_score", "filename_score"):
            value = self._value(document, key, None)
            if value is not None:
                score_parts.append(f"{key}={float(value):.4f}")

        return (
            f"{index}. document_id: {self._value(document, 'document_id')}\n"
            f"file_name: {self._value(document, 'file_name', '')}\n"
            f"file_path: {self._value(document, 'file_path', '')}\n"
            f"matched_reason: {self._value(document, 'matched_reason', '')}\n"
            f"scores: {', '.join(score_parts)}\n"
            f"best_fragment: {fragment}\n"
        )

    @staticmethod
    def _parse_rerank_document_ids(text: str, allowed_ids: set[int]) -> list[int]:
        cleaned = text.strip()
        code_fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.IGNORECASE | re.DOTALL)
        if code_fence:
            cleaned = code_fence.group(1).strip()

        candidates: list[int] = []
        try:
            payload = json.loads(cleaned)
            if isinstance(payload, dict):
                payload = payload.get("order") or payload.get("document_ids") or payload.get("ids") or []
            if isinstance(payload, list):
                for item in payload:
                    candidates.append(int(item))
        except (TypeError, ValueError, json.JSONDecodeError):
            candidates = [int(match) for match in re.findall(r"\b\d+\b", cleaned)]

        ordered: list[int] = []
        seen: set[int] = set()
        for document_id in candidates:
            if document_id not in allowed_ids or document_id in seen:
                continue
            seen.add(document_id)
            ordered.append(document_id)
        return ordered

    @staticmethod
    def _to_context_search_response(search_response) -> DocumentSearchResponse:
        if isinstance(search_response, DocumentSearchResponse):
            return search_response

        documents: list[DocumentResult] = []
        total_chunks = 0
        for document in getattr(search_response, "documents", []):
            best_chunk = getattr(document, "best_chunk", None)
            if best_chunk is None:
                continue
            matched_chunks = list(getattr(document, "matched_chunks", []) or [best_chunk])
            total_chunks += len(matched_chunks)
            documents.append(
                DocumentResult(
                    document_id=int(getattr(document, "document_id")),
                    file_path=str(getattr(document, "file_path", best_chunk.file_path)),
                    file_name=str(getattr(document, "file_name", best_chunk.file_name)),
                    extension=str(getattr(document, "extension", best_chunk.extension)),
                    score=float(getattr(document, "score", 0.0)),
                    matched_chunks=matched_chunks,
                    best_chunk=best_chunk,
                )
            )

        return DocumentSearchResponse(
            query=str(getattr(search_response, "query", "")),
            documents=documents,
            total_documents=len(documents),
            total_chunks=total_chunks,
            time_ms=float(getattr(search_response, "time_ms", 0.0)),
        )

    def _build_file_lookup_answer(self, documents: list[object]) -> str:
        title = "Нашёл возможный файл:" if len(documents) == 1 else "Нашёл возможные файлы:"
        lines = [title]
        for document in documents[:5]:
            file_name = str(self._value(document, "file_name", ""))
            file_path = str(self._value(document, "file_path", ""))
            reason = str(self._value(document, "matched_reason", "совпадение по индексу"))
            best_chunk = self._value(document, "best_chunk", None)
            fragment = self._format_preview(str(self._value(best_chunk, "text", "")))

            lines.append(f"- {file_name}")
            lines.append(f"  путь: {file_path}")
            lines.append(f"  причина: {reason}")
            if fragment:
                lines.append(f"  фрагмент: {fragment}")
        return "\n".join(lines)

    @staticmethod
    def _value(item: object, key: str, default: object = None) -> object:
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    @staticmethod
    def _format_preview(text: str, limit: int = 240) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 3] + "..."

    def _generate_llm_response(
        self,
        *,
        prompt: str,
        token_callback: Callable[[str], None] | None,
    ) -> LLMGenerationResult:
        stream_generate = getattr(self.llm_service, "stream_generate", None)
        if token_callback is not None and callable(stream_generate):
            tokens: list[str] = []
            for token in stream_generate(
                prompt=prompt,
                temperature=self.llm_temperature,
                max_tokens=self.llm_max_tokens,
            ):
                tokens.append(token)
                token_callback(token)
            text = "".join(tokens).strip()
            if not text:
                raise RuntimeError("LLM backend returned empty response")
            return LLMGenerationResult(
                text=text,
                model_name=str(getattr(self.llm_service, "model_name", "streaming-llm")),
            )

        return self.llm_service.generate(
            prompt=prompt,
            temperature=self.llm_temperature,
            max_tokens=self.llm_max_tokens,
        )
