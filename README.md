# TextRiser

Локальный RAG индексатор документов для Windows.

Поддерживает:
- рекурсивную индексацию `.txt`, `.pdf`, `.docx`;
- SQLite хранилище документов, чанков, metadata и FTS5;
- Chroma vector search;
- hybrid search: metadata + filename/path + SQLite FTS5 + vector search;
- PyQt6 UI;
- CLI для индексации, поиска и RAG-ответов;
- unit/integration tests через `pytest`.

## Требования

- Python 3.12.5
- Windows PowerShell
- Установленный [Ollama](https://ollama.com/) (для локального запуска LLM).
- Загруженная модель `qwen2.5:7b-instruct` в Ollama:
  ```powershell
  ollama pull qwen2.5:7b-instruct
  ```
- Для RAG-ответов через LLM: запущенный сервис Ollama (обычно запускается автоматически после установки).

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

Если PowerShell блокирует activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Конфигурация

Настройки читаются из переменных окружения, значения по умолчанию находятся в `app/config.py`.

Чтобы переопределить настройки (в том числе используемую модель):
1. Создайте файл `.env` в корне проекта на основе примера:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Откройте созданный файл `.env` и укажите имя нужной модели в переменной `LLM_MODEL_NAME`. Например:
   ```env
   LLM_MODEL_NAME=qwen2.5:7b-instruct
   ```
   *(Примечание: не забудьте предварительно скачать выбранную модель в Ollama с помощью команды `ollama pull <название_модели>`)*

Пример файла с настройками по умолчанию:

```powershell
Get-Content .env.example
```

Важно: если меняется `EMBEDDING_MODEL_NAME`, нужно заново построить Chroma-индекс:

```powershell
python scripts/run_indexing.py "C:\path\to\docs" --force-reindex
```

Для полной очистки и пересборки:

```powershell
python scripts/run_indexing.py "C:\path\to\docs" --clear-index --force-reindex
```

## Быстрая Проверка

Показать справку по CLI-скриптам с флагами:

```powershell
python scripts/run_indexing.py --help
python scripts/search.py --help
python scripts/ask.py --help
```

Инициализировать SQLite-схему:

```powershell
python scripts/bootstrap_db.py
```

Проверить синтаксис Python-файлов:

```powershell
python -m compileall app scripts
```

Запустить все тесты:

```powershell
pytest
```

Запустить все тесты в тихом режиме:

```powershell
pytest -q
```

Запустить тесты с coverage:

```powershell
pytest --cov=app --cov=scripts --cov-report=term-missing
```

## Тестирование

Все тесты:

```powershell
pytest
```

Все тесты с кратким выводом:

```powershell
pytest -q
```

Показать причины skip/xfail и короткие summaries:

```powershell
pytest -ra
```

Остановиться после первой ошибки:

```powershell
pytest --maxfail=1 -q
```

Собрать список тестов без запуска:

```powershell
pytest --collect-only -q
```

Запустить конкретный файл тестов:

```powershell
pytest tests\test_hybrid_search_service.py -q
```

Запустить несколько файлов тестов нового hybrid search:

```powershell
pytest tests\test_search_normalization.py tests\test_metadata_extractor.py tests\test_fts_search_service.py tests\test_hybrid_search_service.py -q
```

Запустить тесты по имени:

```powershell
pytest -k "hybrid or fts or metadata" -q
```

Запустить один тест:

```powershell
pytest tests\test_hybrid_search_service.py::test_hybrid_search_finds_specific_file_by_authors -q
```

Полный список флагов pytest:

```powershell
pytest --help
```

## Инициализация БД

Команда:

```powershell
python scripts/bootstrap_db.py
```

Флагов у `bootstrap_db.py` нет.

Что делает:
- создает SQLite-файл по пути `SQLITE_DB_PATH` или `data/db/app.db`;
- применяет схему `app/db/schema.sql`;
- создает таблицы `documents`, `chunks`, `document_metadata`, `documents_fts`.

## Индексация

Базовая команда:

```powershell
python scripts/run_indexing.py "C:\path\to\docs"
```

Несколько директорий позиционными аргументами:

```powershell
python scripts/run_indexing.py "C:\docs" "D:\articles"
```

Несколько директорий через `--dir`:

```powershell
python scripts/run_indexing.py --dir "C:\docs" --dir "D:\articles"
```

Если путь не передан, скрипт попробует использовать дефолтный каталог:

```powershell
python scripts/run_indexing.py
```

Полная форма со всеми флагами:

```powershell
python scripts/run_indexing.py "C:\path\to\docs" `
  --dir "D:\another\folder" `
  --log-level INFO `
  --force-reindex `
  --clear-index `
  --progress-every 25 `
  --scan-progress-every 2000 `
  --user-settings "data\user_settings.json"
```

Флаги `scripts/run_indexing.py`:

| Флаг | Значения | По умолчанию | Назначение |
|---|---:|---:|---|
| `paths` | один или несколько путей | нет | Позиционные директории для сканирования |
| `--dir` | путь, можно повторять | `[]` | Дополнительная директория для сканирования |
| `--log-level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` | Уровень логирования |
| `--force-reindex` | flag | `False` | Переиндексировать даже неизмененные файлы |
| `--clear-index` | flag | `False` | Очистить SQLite и Chroma перед индексацией |
| `--progress-every` | число | `25` | Печатать progress каждые N обработанных файлов |
| `--scan-progress-every` | число | `2000` | Печатать progress сканера каждые N filesystem entries |
| `--user-settings` | путь | `None` | Подмешать UI-фильтры из `user_settings.json` |

Рекомендуемая команда для полной пересборки индекса:

```powershell
python scripts/run_indexing.py "C:\path\to\docs" --clear-index --force-reindex --progress-every 20 --scan-progress-every 2000
```

## Поиск

По умолчанию используется hybrid search:

```powershell
python scripts/search.py "найди файл статьи, где авторы Иванов И.И. и Петров П.П."
```

Полная форма со всеми флагами:

```powershell
python scripts/search.py "найди файл статьи, где авторы Иванов И.И. и Петров П.П." `
  --top-k 5 `
  --top-k-chunks 50 `
  --mode hybrid `
  --json `
  --log-level INFO
```

Флаги `scripts/search.py`:

| Флаг | Значения | По умолчанию | Назначение |
|---|---:|---:|---|
| `query` | строка | обязательно | Поисковый запрос |
| `--top-k` | число | `10` | Сколько документов вернуть |
| `--top-k-chunks` | число | `50` | Сколько чанков взять из vector search перед агрегацией |
| `--mode` | `hybrid`, `vector`, `keyword`, `metadata` | `hybrid` | Режим поиска |
| `--json` | flag | `False` | Машиночитаемый JSON-вывод |
| `--log-level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` | Уровень логирования |

Hybrid search:

```powershell
python scripts/search.py "что у меня есть про семантический поиск" --mode hybrid --top-k 5
```

Vector-only search для сравнения:

```powershell
python scripts/search.py "что у меня есть про семантический поиск" --mode vector --top-k 5 --top-k-chunks 50
```

Keyword/FTS search:

```powershell
python scripts/search.py "Иванов Петров" --mode keyword --top-k 5
```

Metadata search:

```powershell
python scripts/search.py "local_search_article.docx" --mode metadata --top-k 5
```

JSON-проверка hybrid search:

```powershell
python scripts/search.py "найди файл статьи, где авторы Иванов И.И. и Петров П.П." --mode hybrid --top-k 5 --json
```

JSON-проверка keyword search:

```powershell
python scripts/search.py "семантический поиск" --mode keyword --top-k 10 --json
```

JSON-проверка metadata search:

```powershell
python scripts/search.py "Иванов Петров" --mode metadata --top-k 10 --json
```

Проверка intent и вклада каналов:

```powershell
python scripts/search.py "найди файл статьи, где авторы Иванов И.И. и Петров П.П." --mode hybrid --top-k 5 --log-level DEBUG
```

## RAG-Ответы Через LLM

Команда:

```powershell
python scripts/ask.py "что говорится про семантический поиск?"
```

Полная форма со всеми флагами:

```powershell
python scripts/ask.py "что говорится про семантический поиск?" `
  --top-k 3 `
  --top-k-chunks 20 `
  --max-context-chunks 8 `
  --max-context-chars 12000 `
  --json `
  --stream-json `
  --log-level INFO
```

Примечание: `--json` и `--stream-json` являются альтернативными режимами вывода. Если передать оба флага, `--stream-json` имеет приоритет.

Флаги `scripts/ask.py`:

| Флаг | Значения | По умолчанию | Назначение |
|---|---:|---:|---|
| `query` | строка | обязательно | Вопрос пользователя |
| `--top-k` | число | `RAG_TOP_N_DOCS` | Сколько документов использовать |
| `--top-k-chunks` | число | `RAG_TOP_K_CHUNKS` | Сколько чанков взять до агрегации |
| `--max-context-chunks` | число | `RAG_MAX_CONTEXT_CHUNKS` | Максимум чанков в LLM-контексте |
| `--max-context-chars` | число | `RAG_MAX_CONTEXT_CHARS` | Максимум символов в LLM-контексте |
| `--json` | flag | `False` | Напечатать один JSON-объект |
| `--stream-json` | flag | `False` | Печатать newline-delimited JSON events |
| `--log-level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` | Уровень логирования |

Обычный вопрос по содержанию:

```powershell
python scripts/ask.py "какие выводы есть про семантический поиск?" --top-k 3 --top-k-chunks 30
```

JSON-ответ:

```powershell
python scripts/ask.py "что говорится про каталогизацию текстовых файлов?" --json
```

Stream JSON для UI/debug:

```powershell
python scripts/ask.py "объясни кратко, что говорится про NLP" --stream-json
```

File lookup через `ask.py`; для таких запросов LLM не должен вызываться:

```powershell
python scripts/ask.py "найди файл статьи, где авторы Иванов И.И. и Петров П.П."
```

## UI

Запуск PyQt6-интерфейса:

```powershell
python scripts/run_ui.py
```

Флагов у `run_ui.py` нет.

В UI:
- кнопка индексации запускает `scripts/run_indexing.py` в отдельном процессе;
- чат использует hybrid search;
- для `FILENAME_LOOKUP`, `AUTHOR_LOOKUP`, `SPECIFIC_FILE_LOOKUP` LLM не вызывается;
- для вопросов по содержанию используется hybrid search + LLM.

## Полный Чеклист Перед Демонстрацией

```powershell
python -m compileall app scripts
pytest -q
python scripts/bootstrap_db.py
python scripts/run_indexing.py "C:\path\to\docs" --force-reindex --progress-every 20 --scan-progress-every 2000
python scripts/search.py "найди файл статьи, где авторы Иванов И.И. и Петров П.П." --mode hybrid --top-k 5
python scripts/search.py "семантический поиск" --mode vector --top-k 5 --top-k-chunks 50
python scripts/search.py "Иванов Петров" --mode keyword --top-k 5
python scripts/search.py "Иванов Петров" --mode metadata --top-k 5
python scripts/ask.py "что говорится про семантический поиск?" --top-k 3 --top-k-chunks 30
python scripts/run_ui.py
```

## Логи

Основной лог:

```powershell
Get-Content data\logs\indexer.log -Tail 100
```

Следить за логом в PowerShell:

```powershell
Get-Content data\logs\indexer.log -Wait -Tail 50
```

В логах hybrid search должны быть записи:
- `Hybrid search started`
- `Query intent detected`
- `Metadata search started/finished`
- `FTS search started/finished`
- `Vector search started/finished`
- `Candidates merged`
- `Hybrid scoring finished`
- `Hybrid search finished`
