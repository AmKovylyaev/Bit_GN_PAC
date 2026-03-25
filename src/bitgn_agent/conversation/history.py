from __future__ import annotations

from bitgn_agent.schemas.agent import AgentStep, HistoryEntry, ToolObservation


class HistoryCompressor:
    def compress_tool_step(
        self,
        step_index: int,
        step: AgentStep,
        observation: ToolObservation,
    ) -> HistoryEntry:
        return HistoryEntry(
            step_index=step_index,
            action_type=step.action_type.value,
            summary=step.thought_summary,
            tool_name=step.tool_call.tool_name if step.tool_call else None,
            tool_args=step.tool_call.tool_args if step.tool_call else None,
            observation_summary=observation.summary,
            grounding=step.grounding,
        )
