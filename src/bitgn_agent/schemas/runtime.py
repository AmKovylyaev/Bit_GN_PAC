from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EpisodeStart(BaseModel):
    session_id: str
    task_id: str
    task_prompt: str
    environment_snapshot: dict[str, Any] = Field(default_factory=dict)


class FinalSubmission(BaseModel):
    accepted: bool
    score: float | None = None
    message: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)
