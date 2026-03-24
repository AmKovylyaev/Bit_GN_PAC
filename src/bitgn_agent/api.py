"""FastAPI application — the primary interface for the agent-assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from bitgn_agent.config import Settings, get_settings
from bitgn_agent.conversation.manager import ConversationManager
from bitgn_agent.memory.qdrant_store import QdrantMemoryStore
from bitgn_agent.observability.jsonl_logger import JsonlTraceLogger
from bitgn_agent.planning.planner import LLMPlanner
from bitgn_agent.planning.validator import StepValidator
from bitgn_agent.runtime.local import LocalFilesystemRuntime

logger = logging.getLogger(__name__)

_store: QdrantMemoryStore | None = None
_settings: Settings | None = None


def _build_store(settings: Settings) -> QdrantMemoryStore:
    embed_fn = None
    if settings.openrouter_api_key:
        try:
            from bitgn_agent.llm.openrouter_factory import build_openrouter_embedder
            embed_fn = build_openrouter_embedder()
        except Exception as exc:
            logger.warning("Failed to build OpenRouter embedder, using hash vectors: %s", exc)

    return QdrantMemoryStore(
        url=settings.qdrant_url or None,
        api_key=settings.qdrant_api_key or None,
        embed_fn=embed_fn,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store, _settings  # noqa: PLW0603
    _settings = get_settings()
    _store = _build_store(_settings)
    _store.ensure_collections()
    logger.info("Agent assistant ready (workspace=%s)", _settings.workspace_path)
    yield
    _store = None


app = FastAPI(
    title="bitgn-agent assistant",
    description="LLM agent-assistant with tool-use planning and Qdrant memory.",
    version="0.2.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    max_steps: int = Field(default=12, ge=1, le=50)


class AskResponse(BaseModel):
    answer: str | None
    steps: int
    session_id: str
    task_id: str
    history: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = "ok"
    qdrant_connected: bool = False
    workspace: str = ""


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    assert _settings is not None and _store is not None

    runtime = LocalFilesystemRuntime(
        workspace_root=_settings.workspace_path,
        task_prompt=req.question,
    )

    planner = LLMPlanner(
        model_name=_settings.llm_model,
        temperature=_settings.llm_temperature,
    )

    log_dir = Path("logs/episodes")
    log_dir.mkdir(parents=True, exist_ok=True)
    trace_logger = JsonlTraceLogger(log_dir / "latest.jsonl")

    manager = ConversationManager(
        planner=planner,
        validator=StepValidator(),
        runtime=runtime,
        logger_=trace_logger,
        memory=_store,
    )

    state = manager.run_episode(max_steps=req.max_steps)

    return AskResponse(
        answer=state.final_response,
        steps=state.step_count,
        session_id=state.session_id,
        task_id=state.task_id,
        history=[h.model_dump(mode="json") for h in state.history],
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    qdrant_ok = False
    if _store is not None:
        try:
            _store.client.get_collections()
            qdrant_ok = True
        except Exception:
            pass

    return HealthResponse(
        status="ok" if qdrant_ok else "degraded",
        qdrant_connected=qdrant_ok,
        workspace=_settings.workspace_path if _settings else "",
    )
