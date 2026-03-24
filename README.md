# bitgn-agent

LLM агент-ассистент с tool-use планированием и Qdrant-памятью.

Работает как самостоятельный REST-сервис (FastAPI + Docker), сохраняя
совместимость с бенчмарком BitGN PAC-1 Sandbox и фейковым sandbox для
офлайн-тестирования.

## Возможности

- **LLM-планирование** через OpenRouter (`openai/gpt-oss-120b:free` по умолчанию) со структурированным выводом через Pydantic
- **REST API** — `POST /ask` принимает вопрос, агент планирует, вызывает инструменты и возвращает ответ
- **Работа с файлами** — `LocalFilesystemRuntime` даёт агенту инструменты `outline`, `search`, `list`, `read`, `write`, `delete` поверх реальной директории, изолированной (sandboxed) к `WORKSPACE_PATH`
- **Обнаружение AGENTS.md** — автоматически находит и читает `AGENTS.md` из рабочего пространства, извлекает поведенческие правила и инструкции по формату ответа через LLM и сохраняет их в Qdrant
- **Ежедневная синхронизация** — cron-задача в Docker-контейнере перечитывает `AGENTS.md`, очищает старые данные и обновляет коллекции Qdrant
- **Инъекция правил** — извлечённые правила подставляются в промпт планировщика на каждом шаге; подсказки по формату ответа применяются при формировании финального ответа
- **Переформатирование ответа** — второй проход через LLM приводит черновой ответ в соответствие с ограничениями формата
- **Валидация шагов** — гейткипер, отклоняющий неизвестные инструменты, повторяющиеся вызовы, необоснованные ответы и нарушения формата
- **Семантическая память** — Qdrant (внешний через Docker или in-memory для тестов) с опциональными эмбеддингами через OpenRouter (NVIDIA Llama Nemotron Embed VL 1B V2, бесплатный тариф) или детерминированными хеш-векторами
- **Устойчивость к rate-limit** — экспоненциальная задержка при 429-ошибках, умный fallback при недоступности LLM, автоопределение существующих данных в Qdrant при рестарте
- **JSONL-трассировка** каждой фазы (bootstrap, plan, validate, tool_result, reformat, final_response)
- **Фейковый sandbox** (`FakeMiniSandbox`) с файловой системой в памяти для офлайн-тестирования
- **Интеграция с реальным BitGN SDK** через ленивые импорты (опциональная зависимость `bitgn`)

## Структура проекта

```text
src/bitgn_agent/
  api.py            # FastAPI-приложение (POST /ask, GET /health)
  config.py         # настройки из переменных окружения
  conversation/     # ConversationManager, сжатие истории
  planning/         # LLMPlanner, DeterministicFakePlanner, StepValidator
  execution/        # исполнение инструментов и повторы
  runtime/
    base.py         # абстрактный интерфейс SandboxRuntime
    local.py        # LocalFilesystemRuntime — работа с реальной ФС
    fake_sandbox.py # FakeMiniSandbox — in-memory для тестов
    sandbox.py      # реальный BitGN SandboxRuntime (опционально)
  discovery/        # поиск AGENTS.md, LLM-экстракция
  memory/           # QdrantMemoryStore (in-memory или внешний)
  observability/    # JSONL-логгер, утилита воспроизведения
  llm/              # фабрики чат-модели и эмбеддера через OpenRouter
  schemas/          # Pydantic-модели
  evaluation/       # запуск эпизодов
testing_workspace/  # тестовые файлы (AGENTS.MD, projects/, employees/)
tests/
scripts/
  run_fake_episode.py   # запуск фейкового эпизода
  replay_trace.py       # воспроизведение JSONL-трассировки
  sync_agents_md.py     # ежедневная синхронизация AGENTS.md -> Qdrant
Dockerfile
docker-compose.yml
docker-entrypoint.sh
```

## Быстрый старт (Docker)

```bash
# 1. Создайте .env с ключом
echo 'OPENROUTER_API_KEY=sk-or-...' > .env

# 2. Запустите
docker compose up -d

# 3. Проверьте здоровье
curl http://localhost:8000/health

# 4. Задайте вопрос
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Кто владелец проекта Atlas?"}'
```

По умолчанию контейнер использует встроенную директорию `testing_workspace/` с
тестовыми файлами. Для своих данных установите `WORKSPACE_PATH` в `.env` или
`docker-compose.yml`.

При первом запуске контейнер:

1. Запускает Qdrant (отдельный контейнер) и создаёт коллекции `rules` и `response_format`.
2. **В фоне** ищет `AGENTS.md` в рабочем пространстве, извлекает правила и формат через LLM, сохраняет в Qdrant. Сервер доступен сразу, не дожидаясь завершения синхронизации.
3. Настраивает cron-задачу для ежедневной повторной синхронизации (по умолчанию в 03:00, настраивается через `SYNC_CRON`).
4. Запускает FastAPI-сервер на порту 8000.

При рестарте контейнер автоматически обнаруживает данные, сохранённые в Qdrant
ранее, и пропускает повторное извлечение через LLM.

## Важно: лимиты бесплатного тарифа OpenRouter

Бесплатные модели на OpenRouter имеют ограничения:

| Лимит | Без кредитов | С $10+ кредитов |
|---|---|---|
| Запросов в минуту | 16 | 16 |
| Запросов в день | **50** | **1 000** |

При исчерпании дневного лимита агент переходит в fallback-режим: собирает
информацию через инструменты (`outline`, `list`, `read`, `search`) и формирует
ответ из собранных данных без LLM.

**Рекомендация:** добавьте $10 кредитов на [openrouter.ai/settings/credits](https://openrouter.ai/settings/credits),
чтобы получить 1 000 бесплатных запросов в день. Кредиты не расходуются на
бесплатные модели — они просто разблокируют повышенный лимит.

Также убедитесь, что в настройках приватности
[openrouter.ai/settings/privacy](https://openrouter.ai/settings/privacy)
разрешён доступ сторонних провайдеров (необходимо для бесплатных моделей).

## Локальная установка (без Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Для API-сервера:

```bash
pip install -e ".[dev,api]"
uvicorn bitgn_agent.api:app --reload
```

Для реального BitGN SDK (требуется доступ к реестру Buf):

```bash
pip install -e ".[dev,bitgn]"
```

## Переменные окружения

| Переменная | По умолчанию | Описание |
|---|---|---|
| `OPENROUTER_API_KEY` | *(обязательна)* | API-ключ с [openrouter.ai](https://openrouter.ai) |
| `LLM_MODEL` | `openai/gpt-oss-120b:free` | Модель для планирования |
| `QDRANT_URL` | *(пусто = in-memory)* | URL внешнего Qdrant (например `http://qdrant:6333`) |
| `QDRANT_API_KEY` | *(пусто)* | API-ключ для Qdrant Cloud |
| `WORKSPACE_PATH` | `testing_workspace/` (в проекте) | Корневая директория рабочего пространства агента |
| `SYNC_CRON` | `0 3 * * *` | Расписание cron для синхронизации AGENTS.md |

## API

### `POST /ask`

Задать вопрос агенту.

```json
{
  "question": "Найди email владельца проекта Atlas",
  "max_steps": 12
}
```

Ответ:

```json
{
  "answer": "alice.brown@company.test",
  "steps": 3,
  "session_id": "sess_abc12345",
  "task_id": "task_def67890",
  "history": [...]
}
```

### `GET /health`

Проверка состояния сервиса и подключения к Qdrant.

## Запуск тестов

```bash
pytest -v
```

Тесты используют `FakeMiniSandbox` и `DeterministicFakePlanner` — API-ключи и внешние сервисы не нужны.

## Запуск фейкового эпизода

```bash
python scripts/run_fake_episode.py
```

## Ручная синхронизация AGENTS.md

```bash
python scripts/sync_agents_md.py
```

Очищает коллекции Qdrant, перечитывает `AGENTS.md` из `WORKSPACE_PATH` и загружает извлечённые правила обратно.

## Архитектура

### Цикл агента

1. **Bootstrap** — `ConversationManager.bootstrap()` стартует эпизод, получает список доступных инструментов, запускает обнаружение AGENTS.md (если Qdrant ещё пуст и используется `LLMPlanner`) и внедряет извлечённые правила в `EpisodeState`.
2. **Plan** — планировщик формирует структурированный `AgentStep` (вызов инструмента или финальный ответ). При ошибках 429 (rate-limit) применяется экспоненциальная задержка (5 → 10 → 20 → 40 с).
3. **Validate** — `StepValidator` проверяет шаг (известные инструменты, дубликаты, обоснованность, формат).
4. **Execute** — если шаг одобрен, инструмент вызывается через runtime; наблюдение сжимается и добавляется в историю.
5. **Respond** — подсказки по формату внедряются, черновой ответ переформатируется вторым проходом через LLM и отправляется.
6. **Fallback** — если LLM недоступен, агент последовательно вызывает безопасные инструменты (`outline` → `list` → `read` обнаруженного файла → `search` по ключевым словам из вопроса) и формирует ответ из собранных данных.

### Режимы работы

| Режим | Runtime | Qdrant | Когда использовать |
|---|---|---|---|
| **Тесты** | `FakeMiniSandbox` | in-memory | `pytest -v` |
| **Локальный ассистент** | `LocalFilesystemRuntime` | in-memory или внешний | `uvicorn bitgn_agent.api:app` |
| **Docker** | `LocalFilesystemRuntime` | внешний (контейнер) | `docker compose up` |
| **BitGN бенчмарк** | `SandboxRuntime` (BitGN SDK) | in-memory | `pip install -e ".[bitgn]"` |

### Набор инструментов (MiniRuntime)

| Инструмент | Описание |
|---|---|
| `outline` | Нерекурсивный обзор папки (файлы с заголовками, подпапки) |
| `search` | Поиск по файлам регулярным выражением |
| `list` | Список непосредственных потомков папки |
| `read` | Чтение полного содержимого файла |
| `write` | Запись содержимого в файл |
| `delete` | Удаление файла |

### Схема AgentStep

| Поле | Описание |
|---|---|
| `current_state` | Оценка агентом текущей ситуации |
| `remaining_work` | Список оставшихся подзадач |
| `thought_summary` | Краткое обоснование выбранного действия |
| `action_type` | `"tool"` или `"respond"` |
| `tool_call` | Имя инструмента и аргументы (при `action_type="tool"`) |
| `final_response` | Текст ответа (при `action_type="respond"`) |
| `grounding` | Список источников, подтверждающих ответ |
| `confidence` | Оценка уверенности от 0.0 до 1.0 |

## События трассировки

Каждая строка JSONL фиксирует одну из фаз:

- `bootstrap` — начальное состояние эпизода
- `plan` — вывод планировщика
- `validate` — решение валидатора
- `tool_result` — наблюдение от инструмента
- `history_append` — сжатая запись истории
- `reformat_response` — до/после переформатирования
- `final_response` — отправленный ответ и обратная связь от runtime
