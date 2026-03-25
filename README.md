## Что есть

- structured next-step planning через Pydantic
- LangChain-совместимый planner interface
- step validator / gatekeeper
- tool execution layer
- JSON logging
- history compression
- fake sandbox runtime
- smoke tests

## Что НЕ зашито

- реальный BitGN SDK/API
- конкретная версия `sgr-agent-core`
- конкретная LLM-модель

## Структура

```text
src/bitgn_agent/
  conversation/   # continuity, history, manager
  planning/       # planner, validator, policy checks
  execution/      # tool execution and retries
  runtime/        # fake sandbox + adapter contract
  observability/  # jsonl trace logging
  llm/            # LangChain/OpenRouter hooks
  schemas/        # Pydantic models
  evaluation/     # episode runner and reports
```

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .[dev]
pytest -q
python scripts/run_fake_episode.py
```

```bash
cd C:\Users\Daniil\Downloads\bitgn_agent_project
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
python -m scripts.run_fake_episode
```

---

smoke test

```bash
pytest -q
```

- цикл запускается,
- агент делает tool calls,
- валидатор проверяет шаги,
- история обновляется,
- финальный ответ формируется,
- trace пишется в лог.

```bash
python scripts/run_fake_episode.py
```

Скрипт создаёт fake sandbox-задачу и прогоняет её через весь conversation manager.

replay по логам

```bash
python scripts/replay_trace.py logs/episodes/latest.jsonl
```

---

## Как потом подключать остальной код

```python
from bitgn_agent.runtime.base import SandboxRuntime
```

и методы:

- `start_episode(...)`
- `list_tools(...)`
- `execute_tool(...)`
- `submit_response(...)`

Если это реализовано, Conversation Manager можно запускать.

---

## Что хранится в логах

- старт эпизода
- context snapshot
- шаг планирования
- решение валидатора
- tool request
- tool response
- compressed history entry
- финальный ответ
- финальный summary

## OpenRouter / GPT-OSS

В проекте есть заготовка под `langchain-openai` и OpenRouter

Когда появится API, можно подключить модель через `bitgn_agent.llm.openrouter_factory.build_openrouter_chat_model()`.

---

## sGr

- current_state
- remaining_work
- action
- tool_call / final_response
- grounding
- confidence

