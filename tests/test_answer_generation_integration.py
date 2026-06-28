from __future__ import annotations

from app.answer_generation_service import AnswerGenerationService
from app.context_builder import ContextBuilder
from app.models import DocumentResult, DocumentSearchResponse, LLMGenerationResult, SearchResult
from app.prompt_builder import PromptBuilder


class FakeDocumentSearchService:
    def search(self, query: str, top_k_chunks: int, top_n_docs: int) -> DocumentSearchResponse:
        _ = query
        _ = top_k_chunks
        _ = top_n_docs
        best_chunk = SearchResult(
            chunk_id="101",
            document_id="1",
            file_path="C:/docs/ml_intro.docx",
            file_name="ml_intro.docx",
            extension=".docx",
            chunk_index=2,
            text="В документе рассматриваются нейронные сети и задачи классификации.",
            score=0.15,
        )
        document = DocumentResult(
            document_id=1,
            file_path="C:/docs/ml_intro.docx",
            file_name="ml_intro.docx",
            extension=".docx",
            score=0.93,
            matched_chunks=[best_chunk],
            best_chunk=best_chunk,
        )
        return DocumentSearchResponse(
            query=query,
            documents=[document],
            total_documents=1,
            total_chunks=1,
            time_ms=12.0,
        )


class FakeLLMService:
    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        _ = prompt
        _ = temperature
        _ = max_tokens
        return LLMGenerationResult(
            text="Найдены материалы по нейронным сетям. Наиболее релевантный файл: ml_intro.docx.",
            model_name="qwen2.5:7b-instruct",
        )


def test_answer_generation_integration_flow(test_logger):
    service = AnswerGenerationService(
        document_search_service=FakeDocumentSearchService(),
        context_builder=ContextBuilder(test_logger),
        prompt_builder=PromptBuilder(),
        llm_service=FakeLLMService(),
        logger=test_logger,
    )

    response = service.answer("Что есть по нейронным сетям?")

    assert response.query == "Что есть по нейронным сетям?"
    assert response.total_documents == 1
    assert response.total_chunks_used == 1
    assert response.model_name == "qwen2.5:7b-instruct"
    assert "ml_intro.docx" in response.answer
