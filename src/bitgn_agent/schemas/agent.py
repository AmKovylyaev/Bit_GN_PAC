from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ActionType(str, Enum):
    TOOL = "tool"
    RESPOND = "respond"


class ToolCall(BaseModel):
    tool_name: str = Field(min_length=1)
    tool_args: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    current_state: str = Field(min_length=1)
    remaining_work: list[str] = Field(default_factory=list)
    thought_summary: str = Field(min_length=1)
    action_type: Literal[ActionType.TOOL, ActionType.RESPOND]
    tool_call: ToolCall | None = None
    final_response: str | None = None
    grounding: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_payload(self) -> "AgentStep":
        if self.action_type == ActionType.TOOL and self.tool_call is None:
            raise ValueError("tool_call is required when action_type='tool'")
        if self.action_type == ActionType.RESPOND and not self.final_response:
            raise ValueError("final_response is required when action_type='respond'")
        if self.action_type == ActionType.RESPOND and self.tool_call is not None:
            raise ValueError("tool_call must be None when action_type='respond'")
        return self


class ValidationResult(BaseModel):
    approved: bool
    reason: str
    feedback: str | None = None


class ToolObservation(BaseModel):
    ok: bool
    tool_name: str
    raw_request: dict[str, Any]
    raw_response: dict[str, Any]
    summary: str
    error: str | None = None


class HistoryEntry(BaseModel):
    step_index: int
    action_type: str
    summary: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    observation_summary: str | None = None
    grounding: list[str] = Field(default_factory=list)


class EpisodeState(BaseModel):
    session_id: str
    task_id: str
    task_prompt: str
    available_tools: list[dict[str, Any]]
    environment_snapshot: dict[str, Any] = Field(default_factory=dict)
    history: list[HistoryEntry] = Field(default_factory=list)
    latest_plan: list[str] = Field(default_factory=list)
    rejected_feedback: list[str] = Field(default_factory=list)
    step_count: int = 0
    done: bool = False
    final_response: str | None = None
    max_steps: int = 12
    injected_rules: list[str] = Field(default_factory=list)
    response_format_hints: list[str] = Field(default_factory=list)

    def tool_names(self) -> set[str]:
        return {tool["name"] for tool in self.available_tools}
