"""Application configuration module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

_DEFAULT_EXCLUDED_DIRS = (
    ".git,.svn,.hg,.vs,.idea,.vscode,__pycache__,.pytest_cache,.mypy_cache,.ruff_cache,"
    ".cache,cache,tmp,temp,logs,log,build,cmake,cmake-build*,out,target,bin,obj,Debug,Release,x64,x86,"
    "node_modules,.venv,venv,env,site-packages,.tox,.nox,vendor,third_party,deps,packages,.gradle,.m2,"
    "Pods,dist,generated,gen,artifacts,AppData,ProgramData,$Recycle.Bin,System Volume Information,"
    "vcpkg-master,*vcpkg*,vim,*vim*,ollama,*ollama*,.ollama,.vim"
)
_DEFAULT_EXCLUDED_FILE_NAMES = (
    "CMakeCache.txt,CMakeOutput.log,CMakeError.log,npm-debug.log,yarn-error.log,msbuild.log,"
    "configure.log,config.log,pip-log.txt,stacktrace.txt,crash.txt,dump.txt,trace.txt,stdout.txt,stderr.txt"
)
_DEFAULT_EXCLUDED_FILE_GLOBS = (
    "*.log,*.tmp,*.temp,*.cache,*.bak,*.old,*.orig,*.dmp,*.stackdump,*.trace,*.pid,*.lock,"
    "*debug*.txt,*error*.txt,*trace*.txt,*crash*.txt,*dump*.txt,*stdout*.txt,*stderr*.txt"
)
_DEFAULT_INCLUDE_FILE_NAMES = (
    "README.txt,readme.txt,notes.txt,todo.txt,requirements.txt,summary.txt,plan.txt,report.txt,manual.txt,"
    "описание.txt,заметки.txt,конспект.txt,план.txt,отчёт.txt"
)
_DEFAULT_INCLUDE_FILE_GLOBS = ""
_DEFAULT_EXCLUDED_PATH_KEYWORDS = ""
_DEFAULT_EXCLUDED_FILE_NAME_KEYWORDS = ""


def _read_csv_env(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _read_optional_int_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw or raw.lower() == "auto":
        return None
    return int(raw)


def _read_bool_env(name: str, default: str) -> bool:
    raw = os.getenv(name, default).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _read_keep_alive_env() -> str | int | None:
    raw = os.getenv("OLLAMA_KEEP_ALIVE", "-1").strip()
    if not raw or raw.lower() in {"auto", "default"}:
        return None
    try:
        return int(raw)
    except ValueError:
        return raw


@dataclass(slots=True)
class Settings:
    """Runtime settings for the indexer application."""

    sqlite_db_path: Path = Path(os.getenv("SQLITE_DB_PATH", "data/db/app.db"))
    chroma_persist_dir: Path = Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma"))
    log_dir: Path = Path(os.getenv("LOG_DIR", "data/logs"))
    index_lock_path: Path = Path(os.getenv("INDEX_LOCK_PATH", "data/index.lock"))
    incremental_use_fast_mtime_check: bool = _read_bool_env("INCREMENTAL_USE_FAST_MTIME_CHECK", "true")
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "paraphrase-multilingual-MiniLM-L12-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    supported_extensions: tuple[str, ...] = tuple(
        ext.strip().lower() for ext in os.getenv("SUPPORTED_EXTENSIONS", ".txt,.pdf,.docx").split(",") if ext.strip()
    )
    llm_backend: str = os.getenv("LLM_BACKEND", "ollama")
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "qwen2.5:7b-instruct")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_request_timeout_sec: int = int(os.getenv("LLM_REQUEST_TIMEOUT_SEC", "120"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "384"))
    rag_response_language: str = os.getenv("RAG_RESPONSE_LANGUAGE", "ru")
    ollama_keep_alive: str | int | None = _read_keep_alive_env()
    ollama_num_gpu: int | None = _read_optional_int_env("OLLAMA_NUM_GPU")
    ollama_main_gpu: int | None = _read_optional_int_env("OLLAMA_MAIN_GPU")
    ollama_num_thread: int | None = _read_optional_int_env("OLLAMA_NUM_THREAD")
    ollama_num_ctx: int | None = _read_optional_int_env("OLLAMA_NUM_CTX")
    ollama_num_batch: int | None = _read_optional_int_env("OLLAMA_NUM_BATCH")
    rag_top_n_docs: int = int(os.getenv("RAG_TOP_N_DOCS", "3"))
    rag_top_k_chunks: int = int(os.getenv("RAG_TOP_K_CHUNKS", "20"))
    rag_max_context_chunks: int = int(os.getenv("RAG_MAX_CONTEXT_CHUNKS", "8"))
    rag_max_context_chars: int = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
    index_excluded_dirs: tuple[str, ...] = _read_csv_env("INDEX_EXCLUDED_DIRS", _DEFAULT_EXCLUDED_DIRS)
    index_excluded_file_names: tuple[str, ...] = _read_csv_env("INDEX_EXCLUDED_FILE_NAMES", _DEFAULT_EXCLUDED_FILE_NAMES)
    index_excluded_file_globs: tuple[str, ...] = _read_csv_env("INDEX_EXCLUDED_FILE_GLOBS", _DEFAULT_EXCLUDED_FILE_GLOBS)
    index_excluded_path_keywords: tuple[str, ...] = _read_csv_env(
        "INDEX_EXCLUDED_PATH_KEYWORDS",
        _DEFAULT_EXCLUDED_PATH_KEYWORDS,
    )
    index_excluded_file_name_keywords: tuple[str, ...] = _read_csv_env(
        "INDEX_EXCLUDED_FILE_NAME_KEYWORDS",
        _DEFAULT_EXCLUDED_FILE_NAME_KEYWORDS,
    )
    index_include_file_names: tuple[str, ...] = _read_csv_env("INDEX_INCLUDE_FILE_NAMES", _DEFAULT_INCLUDE_FILE_NAMES)
    index_include_file_globs: tuple[str, ...] = _read_csv_env("INDEX_INCLUDE_FILE_GLOBS", _DEFAULT_INCLUDE_FILE_GLOBS)
    txt_max_file_size_mb: int = int(os.getenv("TXT_MAX_FILE_SIZE_MB", "25"))
    min_text_length_for_index: int = int(os.getenv("MIN_TEXT_LENGTH_FOR_INDEX", "200"))
    min_alpha_ratio: float = float(os.getenv("MIN_ALPHA_RATIO", "0.40"))
    max_line_length: int = int(os.getenv("MAX_LINE_LENGTH", "500"))
    max_long_line_ratio: float = float(os.getenv("MAX_LONG_LINE_RATIO", "0.30"))
    max_log_line_ratio: float = float(os.getenv("MAX_LOG_LINE_RATIO", "0.30"))
    max_path_token_ratio: float = float(os.getenv("MAX_PATH_TOKEN_RATIO", "0.20"))
    max_repeated_line_ratio: float = float(os.getenv("MAX_REPEATED_LINE_RATIO", "0.50"))
    min_natural_language_ratio: float = float(os.getenv("MIN_NATURAL_LANGUAGE_RATIO", "0.25"))
    max_entropy_score: float = float(os.getenv("MAX_ENTROPY_SCORE", "4.8"))
    noise_score_threshold: int = int(os.getenv("NOISE_SCORE_THRESHOLD", "4"))
    min_non_empty_chars_hard: int = int(os.getenv("MIN_NON_EMPTY_CHARS_HARD", "30"))
    max_non_printable_ratio: float = float(os.getenv("MAX_NON_PRINTABLE_RATIO", "0.10"))
    max_replacement_char_ratio: float = float(os.getenv("MAX_REPLACEMENT_CHAR_RATIO", "0.03"))

    def ensure_data_dirs(self) -> None:
        """Create required data directories if they do not exist."""
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.index_lock_path.parent.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Create and return validated settings."""
    settings = Settings()
    if settings.chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be > 0")
    if settings.chunk_overlap < 0:
        raise ValueError("CHUNK_OVERLAP must be >= 0")
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    if settings.llm_request_timeout_sec <= 0:
        raise ValueError("LLM_REQUEST_TIMEOUT_SEC must be > 0")
    if settings.llm_max_tokens <= 0:
        raise ValueError("LLM_MAX_TOKENS must be > 0")
    if not settings.rag_response_language.strip():
        raise ValueError("RAG_RESPONSE_LANGUAGE must not be empty")
    if settings.ollama_num_gpu is not None and settings.ollama_num_gpu < -1:
        raise ValueError("OLLAMA_NUM_GPU must be >= -1")
    if settings.ollama_main_gpu is not None and settings.ollama_main_gpu < 0:
        raise ValueError("OLLAMA_MAIN_GPU must be >= 0")
    if settings.ollama_num_thread is not None and settings.ollama_num_thread < 0:
        raise ValueError("OLLAMA_NUM_THREAD must be >= 0")
    if settings.ollama_num_ctx is not None and settings.ollama_num_ctx <= 0:
        raise ValueError("OLLAMA_NUM_CTX must be > 0")
    if settings.ollama_num_batch is not None and settings.ollama_num_batch <= 0:
        raise ValueError("OLLAMA_NUM_BATCH must be > 0")
    if settings.rag_top_n_docs <= 0:
        raise ValueError("RAG_TOP_N_DOCS must be > 0")
    if settings.rag_top_k_chunks <= 0:
        raise ValueError("RAG_TOP_K_CHUNKS must be > 0")
    if settings.rag_max_context_chunks <= 0:
        raise ValueError("RAG_MAX_CONTEXT_CHUNKS must be > 0")
    if settings.rag_max_context_chars <= 0:
        raise ValueError("RAG_MAX_CONTEXT_CHARS must be > 0")
    if settings.txt_max_file_size_mb <= 0:
        raise ValueError("TXT_MAX_FILE_SIZE_MB must be > 0")
    if settings.max_line_length <= 0:
        raise ValueError("MAX_LINE_LENGTH must be > 0")
    if settings.noise_score_threshold <= 0:
        raise ValueError("NOISE_SCORE_THRESHOLD must be > 0")
    if settings.min_non_empty_chars_hard <= 0:
        raise ValueError("MIN_NON_EMPTY_CHARS_HARD must be > 0")
    settings.ensure_data_dirs()
    return settings
