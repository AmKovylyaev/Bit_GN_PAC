from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from bitgn_agent.schemas.agent import ToolObservation
from bitgn_agent.schemas.runtime import EpisodeStart, FinalSubmission


class SandboxRuntime(ABC):
    @abstractmethod
    def start_episode(self, task_id: str | None = None) -> EpisodeStart:
        raise NotImplementedError

    @abstractmethod
    def list_tools(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> ToolObservation:
        raise NotImplementedError

    @abstractmethod
    def submit_response(self, final_response: str) -> FinalSubmission:
        raise NotImplementedError
