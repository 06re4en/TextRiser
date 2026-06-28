from __future__ import annotations

from app.models import LLMGenerationResult
from app.search.query_analyzer import QueryAnalyzer
from app.search.query_intent import QueryIntent


class StubClassifierLLM:
    def __init__(self, payload: str):
        self.payload = payload
        self.calls = 0

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        _ = prompt
        _ = temperature
        _ = max_tokens
        self.calls += 1
        return LLMGenerationResult(text=self.payload, model_name="classifier")


def test_query_analyzer_detects_specific_lab_file_lookup():
    query = (
        'найди мне, пожалуйста, Лабораторную работу №1 по Корпоративным информационным системам '
        'студента Хаунов Д.И. и преподавателя Ольшевский А.И. на тему "Создание бухгалтерских документов"'
    )

    analysis = QueryAnalyzer().analyze(query)

    assert analysis.intent == QueryIntent.SPECIFIC_FILE_LOOKUP
    assert analysis.confidence >= 0.75
    assert analysis.scoring_profile.keyword_weight > analysis.scoring_profile.vector_weight
    assert analysis.scoring_profile.metadata_weight > analysis.scoring_profile.vector_weight
    assert analysis.entities.lab_numbers == ["1"]
    assert "хаунов" in analysis.entities.surnames
    assert "ольшевский" in analysis.entities.surnames
    assert "создание бухгалтерских документов" in analysis.entities.quoted_phrases


def test_query_analyzer_detects_qa_query_with_vector_dominant_profile():
    analysis = QueryAnalyzer().analyze(
        "Какие есть методы обработки фотографий. Назови названия методов и что они делают?"
    )

    assert analysis.intent == QueryIntent.QA_OVER_DOCUMENTS
    assert analysis.confidence >= 0.5
    assert analysis.scoring_profile.vector_weight > analysis.scoring_profile.keyword_weight
    assert analysis.scoring_profile.vector_weight > analysis.scoring_profile.metadata_weight


def test_query_analyzer_uses_llm_only_for_low_confidence_query():
    llm = StubClassifierLLM('{"intent": "qa_over_documents", "confidence": 0.82}')
    analyzer = QueryAnalyzer(llm_service=llm, llm_confidence_threshold=0.60)

    analysis = analyzer.analyze("обработка фотографий", use_llm=True)

    assert llm.calls == 1
    assert analysis.intent == QueryIntent.QA_OVER_DOCUMENTS
    assert analysis.classifier == "llm"


def test_query_analyzer_skips_llm_for_high_confidence_query():
    llm = StubClassifierLLM('{"intent": "semantic_search", "confidence": 0.1}')
    analyzer = QueryAnalyzer(llm_service=llm, llm_confidence_threshold=0.60)

    analysis = analyzer.analyze("найди файл report.docx", use_llm=True)

    assert llm.calls == 0
    assert analysis.intent == QueryIntent.FILENAME_LOOKUP
    assert analysis.classifier == "rules"

