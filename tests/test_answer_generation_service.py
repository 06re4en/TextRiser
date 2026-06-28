from __future__ import annotations

from app.answer_generation_service import AnswerGenerationService
from app.models import (
    ContextChunk,
    DocumentResult,
    DocumentSearchResponse,
    HybridSearchResponse,
    HybridSearchResult,
    LLMGenerationResult,
    SearchResult,
)
from app.prompt_builder import PromptBuilder


def _chunk(chunk_id: str, document_id: str, text: str, score: float = 0.2) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        file_path=f"C:/docs/{document_id}.txt",
        file_name=f"{document_id}.txt",
        extension=".txt",
        chunk_index=0,
        text=text,
        score=score,
    )


def _document(document_id: int, text: str) -> DocumentResult:
    best = _chunk(str(document_id * 10 + 1), str(document_id), text=text)
    return DocumentResult(
        document_id=document_id,
        file_path=f"C:/docs/{document_id}.txt",
        file_name=f"{document_id}.txt",
        extension=".txt",
        score=0.9,
        matched_chunks=[best],
        best_chunk=best,
    )


class StubDocumentSearchService:
    def __init__(self, response: DocumentSearchResponse):
        self.response = response
        self.calls = 0

    def search(self, query: str, top_k_chunks: int, top_n_docs: int) -> DocumentSearchResponse:
        _ = query
        _ = top_k_chunks
        _ = top_n_docs
        self.calls += 1
        return self.response


class StubContextBuilder:
    def __init__(self, chunks: list[ContextChunk]):
        self.chunks = chunks

    def build(self, search_response, max_context_chunks: int, max_context_chars: int) -> list[ContextChunk]:
        _ = search_response
        _ = max_context_chunks
        _ = max_context_chars
        return self.chunks


class StubLLMService:
    def __init__(self, should_fail: bool = False):
        self.should_fail = should_fail
        self.calls = 0

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        _ = prompt
        _ = temperature
        _ = max_tokens
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("ollama unavailable")
        return LLMGenerationResult(text="LLM answer", model_name="qwen2.5:7b-instruct")


class RerankLLMService:
    def __init__(self, order: str = "[2, 1]"):
        self.order = order
        self.calls = 0

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        _ = prompt
        _ = temperature
        _ = max_tokens
        self.calls += 1
        return LLMGenerationResult(text=self.order, model_name="reranker-model")


def _context_chunk(document_id: int, chunk_id: int, text: str) -> ContextChunk:
    return ContextChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        file_path=f"C:/docs/{document_id}.txt",
        file_name=f"{document_id}.txt",
        extension=".txt",
        chunk_index=0,
        text=text,
        relevance_score=0.8,
        is_best_chunk=True,
    )


def test_answer_service_empty_query_raises(test_logger):
    response = DocumentSearchResponse(query="q", documents=[], total_documents=0, total_chunks=0, time_ms=1.0)
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([]),
        prompt_builder=PromptBuilder(),
        llm_service=StubLLMService(),
        logger=test_logger,
    )
    try:
        service.answer("   ")
    except ValueError as exc:
        assert "query" in str(exc)
    else:
        raise AssertionError("ValueError expected")


def test_answer_service_no_documents_returns_no_results_without_llm(test_logger):
    response = DocumentSearchResponse(query="q", documents=[], total_documents=0, total_chunks=0, time_ms=1.0)
    llm = StubLLMService()
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([]),
        prompt_builder=PromptBuilder(),
        llm_service=llm,
        logger=test_logger,
    )

    result = service.answer("python")

    assert llm.calls == 0
    assert result.total_documents == 0
    assert result.total_chunks_used == 0
    assert "не найдены" in result.answer


def test_answer_service_calls_llm_when_documents_exist(test_logger):
    documents = [_document(1, "neural networks intro")]
    response = DocumentSearchResponse(query="q", documents=documents, total_documents=1, total_chunks=1, time_ms=5.0)
    llm = StubLLMService()
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([_context_chunk(1, 11, "neural networks intro")]),
        prompt_builder=PromptBuilder(),
        llm_service=llm,
        logger=test_logger,
    )

    result = service.answer("python")

    assert llm.calls == 1
    assert result.answer == "LLM answer"
    assert result.model_name == "qwen2.5:7b-instruct"


def test_answer_service_llm_error_fallback_with_warning(test_logger):
    documents = [_document(1, "neural networks intro")]
    response = DocumentSearchResponse(query="q", documents=documents, total_documents=1, total_chunks=1, time_ms=5.0)
    llm = StubLLMService(should_fail=True)
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([_context_chunk(1, 11, "neural networks intro")]),
        prompt_builder=PromptBuilder(),
        llm_service=llm,
        logger=test_logger,
    )

    result = service.answer("python")

    assert llm.calls == 1
    assert result.warning is not None
    assert "failed" in result.warning
    assert "найдены релевантные документы" in result.answer


def test_answer_service_fills_timings_and_model_name(test_logger):
    documents = [_document(1, "neural networks intro")]
    response = DocumentSearchResponse(query="q", documents=documents, total_documents=1, total_chunks=1, time_ms=7.5)
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([_context_chunk(1, 11, "neural networks intro")]),
        prompt_builder=PromptBuilder(),
        llm_service=StubLLMService(),
        logger=test_logger,
    )

    result = service.answer("python")

    assert result.search_time_ms == 7.5
    assert result.generation_time_ms >= 0
    assert result.total_time_ms >= result.generation_time_ms
    assert result.model_name == "qwen2.5:7b-instruct"


def test_answer_service_reranks_lookup_documents_by_llm_order(test_logger):
    doc_1_chunk = _chunk("11", "1", "first document")
    doc_2_chunk = _chunk("21", "2", "second document")
    response = HybridSearchResponse(
        query="найди файл статьи",
        intent="specific_file_lookup",
        total_documents=2,
        time_ms=5.0,
        documents=[
            HybridSearchResult(
                document_id=1,
                file_path="C:/docs/score_first.txt",
                file_name="score_first.txt",
                extension=".txt",
                score=0.99,
                vector_score=0.9,
                keyword_score=0.9,
                metadata_score=0.9,
                filename_score=0.9,
                matched_reason="score order",
                best_chunk=doc_1_chunk,
            ),
            HybridSearchResult(
                document_id=2,
                file_path="C:/docs/model_first.txt",
                file_name="model_first.txt",
                extension=".txt",
                score=0.50,
                vector_score=0.4,
                keyword_score=0.4,
                metadata_score=0.4,
                filename_score=0.4,
                matched_reason="model order",
                best_chunk=doc_2_chunk,
            ),
        ],
    )
    llm = RerankLLMService("[2, 1]")
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([]),
        prompt_builder=PromptBuilder(),
        llm_service=llm,
        logger=test_logger,
    )

    result = service.answer("найди файл статьи")

    assert llm.calls == 1
    assert [document.document_id for document in result.documents] == [2, 1]
    assert "model_first.txt" in result.answer
    assert result.model_name == "reranker-model"


def test_answer_service_semantic_results_keep_evidence_documents_before_metadata_only(test_logger):
    evidence_chunk = _chunk("21", "2", "photo processing fragment")
    response = HybridSearchResponse(
        query="методы обработки фотографий",
        intent="semantic_search",
        total_documents=2,
        time_ms=5.0,
        documents=[
            HybridSearchResult(
                document_id=1,
                file_path="C:/docs/metadata_only.txt",
                file_name="metadata_only.txt",
                extension=".txt",
                score=0.99,
                vector_score=0.0,
                keyword_score=0.5,
                metadata_score=0.9,
                filename_score=0.0,
                matched_reason="metadata only",
                best_chunk=None,
            ),
            HybridSearchResult(
                document_id=2,
                file_path="C:/docs/evidence.txt",
                file_name="evidence.txt",
                extension=".txt",
                score=0.50,
                vector_score=0.8,
                keyword_score=0.1,
                metadata_score=0.1,
                filename_score=0.0,
                matched_reason="semantic evidence",
                best_chunk=evidence_chunk,
            ),
        ],
    )
    llm = RerankLLMService("[1, 2]")
    service = AnswerGenerationService(
        document_search_service=StubDocumentSearchService(response),
        context_builder=StubContextBuilder([]),
        prompt_builder=PromptBuilder(),
        llm_service=llm,
        logger=test_logger,
    )

    result = service.answer("методы обработки фотографий")

    assert llm.calls == 0
    assert [document.document_id for document in result.documents] == [2, 1]
