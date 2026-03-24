from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from bitgn_agent.planning.base import Planner
from bitgn_agent.schemas.agent import AgentStep, EpisodeState


class LangChainStructuredPlanner(Planner):
    """Planner для реальной LLM-интеграции.

    Работает, когда передан совместимый chat model из LangChain.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.parser = PydanticOutputParser(pydantic_object=AgentStep)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a sandbox agent planner. Return only a valid structured next step.\n{format_instructions}",
                ),
                (
                    "human",
                    "Task: {task_prompt}\n"
                    "Tools: {tools}\n"
                    "History: {history}\n"
                    "Latest plan: {latest_plan}\n"
                    "Rejected feedback: {rejected_feedback}\n"
                    "Environment snapshot: {environment_snapshot}",
                ),
            ]
        )

    def plan(self, state: EpisodeState) -> AgentStep:
        chain = self.prompt | self.model | self.parser
        return chain.invoke(
            {
                "format_instructions": self.parser.get_format_instructions(),
                "task_prompt": state.task_prompt,
                "tools": state.available_tools,
                "history": [h.model_dump(mode="json") for h in state.history],
                "latest_plan": state.latest_plan,
                "rejected_feedback": state.rejected_feedback,
                "environment_snapshot": state.environment_snapshot,
            }
        )
