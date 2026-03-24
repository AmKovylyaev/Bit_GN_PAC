from __future__ import annotations

from abc import ABC, abstractmethod

from bitgn_agent.schemas.agent import AgentStep, EpisodeState


class Planner(ABC):
    @abstractmethod
    def plan(self, state: EpisodeState) -> AgentStep:
        raise NotImplementedError
