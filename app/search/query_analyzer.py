"""Hybrid query analysis for adaptive search scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Protocol

from app.models import LLMGenerationResult
from app.search.normalization import extract_person_surnames, normalize_text, tokenize_normalized
from app.search.query_intent import QueryIntent

_LOOKUP_VERBS = ("найди", "покажи", "открой", "где", "найти", "показать", "find", "show", "open")
_FILE_WORDS = ("файл", "файла", "документ", "документа", "docx", "pdf", "txt")
_WORK_TYPE_WORDS = ("лабораторн", "работа", "отчет", "отчёт", "реферат", "статья", "практическ", "курсов")
_AUTHOR_WORDS = ("автор", "авторы", "студент", "студента", "выполнил", "написал", "написана")
_TEACHER_WORDS = ("преподавател", "проверил", "руководител")
_PATH_WORDS = ("семестр", "кафедра", "дисциплина", "кис", "асд", "ос", "итво")
_QA_PATTERNS = (
    "что говорится",
    "что делают",
    "какие есть",
    "какие методы",
    "назови",
    "объясни",
    "расскажи",
    "какие выводы",
    "что такое",
)
_QUESTION_WORDS = ("что", "какие", "какой", "как", "почему", "зачем", "сколько")
_SEMANTIC_PATTERNS = ("что у меня есть про", "найди информацию", "документы по теме", "материалы по теме")
_DEFINITION_WORDS = ("метод", "методы", "определение", "понятие", "суть", "принцип")


class QueryClassifierLLM(Protocol):
    """Minimal LLM interface used by optional query classification."""

    def generate(self, prompt: str, temperature: float, max_tokens: int) -> LLMGenerationResult:
        """Generate a compact classification response."""


@dataclass(slots=True, frozen=True)
class ScoringProfile:
    """Adaptive hybrid scoring weights and candidate-pool limits."""

    vector_weight: float
    keyword_weight: float
    metadata_weight: float
    filename_weight: float
    metadata_top_k: int = 50
    fts_top_k: int = 50
    vector_top_k_docs: int = 20


@dataclass(slots=True, frozen=True)
class ExtractedQueryEntities:
    """Structured exact-search signals extracted from a user query."""

    surnames: list[str] = field(default_factory=list)
    quoted_phrases: list[str] = field(default_factory=list)
    title_phrases: list[str] = field(default_factory=list)
    lab_numbers: list[str] = field(default_factory=list)
    file_extensions: list[str] = field(default_factory=list)
    discipline_terms: list[str] = field(default_factory=list)
    normalized_tokens: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class QueryAnalysis:
    """Full classifier output used by hybrid search."""

    query: str
    normalized_query: str
    intent: QueryIntent
    confidence: float
    scoring_profile: ScoringProfile
    entities: ExtractedQueryEntities
    classifier: str
    signals: list[str] = field(default_factory=list)


class QueryAnalyzer:
    """Classify query direction and build adaptive scoring profile."""

    def __init__(
        self,
        llm_service: QueryClassifierLLM | None = None,
        llm_confidence_threshold: float = 0.55,
        llm_max_tokens: int = 160,
    ):
        self.llm_service = llm_service
        self.llm_confidence_threshold = llm_confidence_threshold
        self.llm_max_tokens = llm_max_tokens

    def analyze(self, query: str, *, use_llm: bool = False) -> QueryAnalysis:
        """Analyze query with rules first and optional LLM fallback for ambiguity."""
        rule_analysis = self._analyze_with_rules(query)
        if not use_llm or self.llm_service is None:
            return rule_analysis
        if rule_analysis.confidence >= self.llm_confidence_threshold:
            return rule_analysis

        llm_analysis = self._try_llm_analysis(query=query, fallback=rule_analysis)
        return llm_analysis or rule_analysis

    def _analyze_with_rules(self, query: str) -> QueryAnalysis:
        normalized = normalize_text(query)
        entities = self._extract_entities(query)
        signals: list[str] = []

        lookup_score = 0.0
        qa_score = 0.0
        filename_score = 0.0
        author_score = 0.0
        semantic_score = 0.25

        if self._has_any(normalized, _LOOKUP_VERBS):
            lookup_score += 0.18
            signals.append("lookup_verb")
        if self._has_any(normalized, _FILE_WORDS):
            lookup_score += 0.20
            filename_score += 0.20
            signals.append("file_word")
        if self._has_any(normalized, _WORK_TYPE_WORDS):
            lookup_score += 0.22
            signals.append("work_type")
        if entities.lab_numbers:
            lookup_score += 0.22
            filename_score += 0.20
            signals.append("lab_number")
        if entities.file_extensions:
            filename_score += 0.45
            signals.append("file_extension")
        if entities.surnames:
            lookup_score += 0.16
            author_score += 0.35
            signals.append("person_names")
        if self._has_any(normalized, _AUTHOR_WORDS):
            author_score += 0.25
            lookup_score += 0.08
            signals.append("author_word")
        if self._has_any(normalized, _TEACHER_WORDS):
            lookup_score += 0.08
            author_score += 0.15
            signals.append("teacher_word")
        if entities.quoted_phrases or entities.title_phrases:
            lookup_score += 0.18
            semantic_score += 0.10
            signals.append("title_or_phrase")
        if entities.discipline_terms:
            lookup_score += 0.14
            semantic_score += 0.10
            signals.append("discipline")
        if self._has_any(normalized, _PATH_WORDS):
            lookup_score += 0.10
            filename_score += 0.10
            signals.append("path_word")

        if self._has_any(normalized, _QA_PATTERNS):
            qa_score += 0.55
            semantic_score += 0.20
            signals.append("qa_pattern")
        if self._has_any(normalized, _QUESTION_WORDS):
            qa_score += 0.20
            semantic_score += 0.10
            signals.append("question_word")
        if self._has_any(normalized, _SEMANTIC_PATTERNS):
            semantic_score += 0.35
            signals.append("semantic_pattern")
        if self._has_any(normalized, _DEFINITION_WORDS):
            qa_score += 0.25
            semantic_score += 0.20
            signals.append("definition_word")

        intent, confidence = self._choose_intent(
            lookup_score=lookup_score,
            qa_score=qa_score,
            filename_score=filename_score,
            author_score=author_score,
            semantic_score=semantic_score,
            signals=signals,
        )
        return QueryAnalysis(
            query=query,
            normalized_query=normalized,
            intent=intent,
            confidence=confidence,
            scoring_profile=self._build_scoring_profile(intent=intent, entities=entities, confidence=confidence),
            entities=entities,
            classifier="rules",
            signals=signals,
        )

    def _try_llm_analysis(self, *, query: str, fallback: QueryAnalysis) -> QueryAnalysis | None:
        prompt = _build_llm_classifier_prompt(query)
        try:
            result = self.llm_service.generate(prompt=prompt, temperature=0.0, max_tokens=self.llm_max_tokens)
            payload = _parse_llm_json(result.text)
            intent = QueryIntent(str(payload.get("intent", fallback.intent.value)))
            confidence = _clamp_float(payload.get("confidence", fallback.confidence), 0.0, 1.0)
        except Exception:
            return None

        return QueryAnalysis(
            query=fallback.query,
            normalized_query=fallback.normalized_query,
            intent=intent,
            confidence=confidence,
            scoring_profile=self._build_scoring_profile(
                intent=intent,
                entities=fallback.entities,
                confidence=confidence,
            ),
            entities=fallback.entities,
            classifier="llm",
            signals=[*fallback.signals, "llm_classifier"],
        )

    def _extract_entities(self, query: str) -> ExtractedQueryEntities:
        normalized_tokens = tokenize_normalized(query, min_len=2)
        quoted_phrases = _extract_quoted_phrases(query)
        title_phrases = _extract_title_phrases(query)
        return ExtractedQueryEntities(
            surnames=extract_person_surnames(query),
            quoted_phrases=[normalize_text(phrase) for phrase in quoted_phrases if normalize_text(phrase)],
            title_phrases=[normalize_text(phrase) for phrase in title_phrases if normalize_text(phrase)],
            lab_numbers=_extract_lab_numbers(query),
            file_extensions=_extract_file_extensions(query),
            discipline_terms=_extract_discipline_terms(query),
            normalized_tokens=normalized_tokens,
        )

    @staticmethod
    def _choose_intent(
        *,
        lookup_score: float,
        qa_score: float,
        filename_score: float,
        author_score: float,
        semantic_score: float,
        signals: list[str],
    ) -> tuple[QueryIntent, float]:
        if filename_score >= 0.50:
            return QueryIntent.FILENAME_LOOKUP, min(0.95, filename_score + 0.20)
        if lookup_score >= 0.58:
            return QueryIntent.SPECIFIC_FILE_LOOKUP, min(0.95, lookup_score)
        if author_score >= 0.45 and lookup_score >= 0.35:
            return QueryIntent.SPECIFIC_FILE_LOOKUP, min(0.85, max(author_score, lookup_score))
        if author_score >= 0.45:
            return QueryIntent.AUTHOR_LOOKUP, min(0.85, author_score)
        if qa_score >= 0.50 and lookup_score < 0.55:
            return QueryIntent.QA_OVER_DOCUMENTS, min(0.90, qa_score)
        if semantic_score >= 0.45 or "semantic_pattern" in signals:
            return QueryIntent.SEMANTIC_SEARCH, min(0.80, semantic_score)
        return QueryIntent.SEMANTIC_SEARCH, 0.45

    @staticmethod
    def _build_scoring_profile(
        *,
        intent: QueryIntent,
        entities: ExtractedQueryEntities,
        confidence: float,
    ) -> ScoringProfile:
        if intent == QueryIntent.FILENAME_LOOKUP:
            return ScoringProfile(0.05, 0.15, 0.20, 0.60, metadata_top_k=80, fts_top_k=50, vector_top_k_docs=20)
        if intent == QueryIntent.AUTHOR_LOOKUP:
            return ScoringProfile(0.08, 0.27, 0.55, 0.10, metadata_top_k=80, fts_top_k=80, vector_top_k_docs=20)
        if intent == QueryIntent.SPECIFIC_FILE_LOOKUP:
            keyword = 0.40
            metadata = 0.30
            filename = 0.18
            vector = 0.12
            if entities.quoted_phrases or entities.title_phrases:
                keyword += 0.05
                vector -= 0.03
            if entities.lab_numbers or entities.discipline_terms:
                metadata += 0.03
                filename += 0.02
                vector -= 0.05
            return _normalize_profile(vector, keyword, metadata, filename, metadata_top_k=80, fts_top_k=80, vector_top_k_docs=25)
        if intent == QueryIntent.QA_OVER_DOCUMENTS:
            return ScoringProfile(0.65, 0.20, 0.10, 0.05, metadata_top_k=40, fts_top_k=50, vector_top_k_docs=30)

        vector = 0.60 if confidence >= 0.55 else 0.55
        return ScoringProfile(vector, 0.22, 0.13, 0.05, metadata_top_k=40, fts_top_k=50, vector_top_k_docs=30)

    @staticmethod
    def _has_any(normalized_query: str, patterns: tuple[str, ...]) -> bool:
        return any(pattern in normalized_query for pattern in patterns)


def _normalize_profile(
    vector: float,
    keyword: float,
    metadata: float,
    filename: float,
    *,
    metadata_top_k: int,
    fts_top_k: int,
    vector_top_k_docs: int,
) -> ScoringProfile:
    total = max(vector + keyword + metadata + filename, 1e-9)
    return ScoringProfile(
        vector / total,
        keyword / total,
        metadata / total,
        filename / total,
        metadata_top_k=metadata_top_k,
        fts_top_k=fts_top_k,
        vector_top_k_docs=vector_top_k_docs,
    )


def _extract_quoted_phrases(query: str) -> list[str]:
    return [match.strip() for match in re.findall(r"[\"'«»](.{3,}?)[\"'«»]", query or "") if match.strip()]


def _extract_title_phrases(query: str) -> list[str]:
    matches = re.findall(r"(?:тема|на тему|названи[ея]|заголовок)\s*[:\-]?\s*[\"'«»]?(.{4,120})", query or "", re.IGNORECASE)
    result: list[str] = []
    for match in matches:
        cleaned = re.split(r"[?.!;\n]", match, maxsplit=1)[0].strip(" \"'«»")
        if cleaned:
            result.append(cleaned)
    return result


def _extract_lab_numbers(query: str) -> list[str]:
    numbers = re.findall(r"(?:лабораторн\w*\s+работ\w*|лр|lr|lab)\s*(?:№|#|n|no\.?)?\s*(\d{1,3})", query or "", re.IGNORECASE)
    result: list[str] = []
    for number in numbers:
        normalized = str(int(number))
        if normalized not in result:
            result.append(normalized)
    return result


def _extract_file_extensions(query: str) -> list[str]:
    extensions = re.findall(r"\.(txt|pdf|docx)\b", query or "", re.IGNORECASE)
    result: list[str] = []
    for extension in extensions:
        normalized = extension.lower()
        if normalized not in result:
            result.append(normalized)
    return result


def _extract_discipline_terms(query: str) -> list[str]:
    result: list[str] = []
    patterns = (
        r"по\s+([А-Яа-яЁёA-Za-z ]{4,80}?)(?:\s+студент|\s+преподавател|\s+на тему|$)",
        r"дисциплин[еы]\s+[\"'«»]?([А-Яа-яЁёA-Za-z ]{4,80})",
    )
    for pattern in patterns:
        for match in re.findall(pattern, query or "", re.IGNORECASE):
            normalized = normalize_text(match)
            if normalized and normalized not in result:
                result.append(normalized)
    return result


def _build_llm_classifier_prompt(query: str) -> str:
    return (
        "Classify a local document search query. Return only JSON.\n"
        "Allowed intents: semantic_search, specific_file_lookup, filename_lookup, author_lookup, qa_over_documents.\n"
        "Use specific_file_lookup when the user is looking for a concrete file/report/lab/article by exact attributes.\n"
        "Use qa_over_documents when the user asks a question about content or wants an explanation.\n"
        "Schema: {\"intent\":\"...\",\"confidence\":0.0}\n"
        f"Query: {query}\n"
        "JSON:"
    )


def _parse_llm_json(text: str) -> dict[str, object]:
    cleaned = text.strip()
    code_fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.IGNORECASE | re.DOTALL)
    if code_fence:
        cleaned = code_fence.group(1).strip()
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("LLM classifier response must be a JSON object")
    return payload


def _clamp_float(value: object, lower: float, upper: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return lower
    return min(max(parsed, lower), upper)




