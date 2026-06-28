"""Prompt templates for grounded answer generation."""

from __future__ import annotations

from app.models import ContextChunk, DocumentResult, HybridSearchResult


class PromptBuilder:
    """Build prompt payloads for answer generation and fallback messages."""

    def __init__(self, response_language: str = "ru"):
        self.response_language = response_language.strip().lower() or "ru"

    def build_answer_prompt(self, query: str, context_chunks: list[ContextChunk]) -> str:
        """Build strict grounded prompt from user query and selected chunks."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        if not context_chunks:
            raise ValueError("context_chunks must not be empty")

        context_blocks = "\n\n".join(self._format_context_chunk(item) for item in context_chunks)
        language_instruction = self._language_instruction()
        return (
            "SYSTEM INSTRUCTION:\n"
            "You are an assistant for local document search.\n"
            "Answer only from CONTEXT below.\n"
            "Do not invent facts.\n"
            "If context is insufficient, explicitly say that data is insufficient.\n"
            "Reference only files present in CONTEXT.\n"
            "Answer briefly and in a business style.\n"
            f"{language_instruction}\n"
            "\n"
            "OUTPUT FORMAT:\n"
            "1) Short conclusion for the query.\n"
            "2) What was found by essence.\n"
            "3) Most relevant files.\n"
            "4) If needed, state that data is insufficient.\n"
            "\n"
            f"USER QUERY:\n{normalized_query}\n"
            "\n"
            f"CONTEXT:\n{context_blocks}\n"
        )

    def _language_instruction(self) -> str:
        if self.response_language.startswith("ru"):
            return "Answer strictly in Russian language."
        if self.response_language.startswith("en"):
            return "Answer strictly in English language."
        return f"Answer strictly in language: {self.response_language}."

    @staticmethod
    def build_no_results_message(query: str) -> str:
        """Build no-results message when retrieval returns no relevant documents."""
        return (
            f'По запросу "{query}" релевантные документы не найдены в текущем индексе. '
            "Уточните формулировку запроса или обновите индекс."
        )

    def build_fallback_answer(self, query: str, documents: list[DocumentResult | HybridSearchResult]) -> str:
        """Build deterministic fallback answer without LLM generation."""
        if not documents:
            return self.build_no_results_message(query)

        top_files = ", ".join(document.file_name for document in documents[:3])
        lines = [f'По запросу "{query}" найдены релевантные документы: {top_files}.', "Кратко по содержанию:"]
        for document in documents[:3]:
            if document.best_chunk is None:
                preview = getattr(document, "matched_reason", "")
            else:
                preview = " ".join(document.best_chunk.text.split())
            if len(preview) > 180:
                preview = preview[:177] + "..."
            lines.append(f"- {document.file_name}: {preview}")
        return "\n".join(lines)

    @staticmethod
    def _format_context_chunk(chunk: ContextChunk) -> str:
        return (
            "[DOCUMENT]\n"
            f"file_name: {chunk.file_name}\n"
            f"file_path: {chunk.file_path}\n"
            f"chunk_index: {chunk.chunk_index}\n"
            f"relevance_score: {chunk.relevance_score:.4f}\n"
            f"is_best_chunk: {str(chunk.is_best_chunk).lower()}\n"
            "text:\n"
            f"{chunk.text}"
        )
