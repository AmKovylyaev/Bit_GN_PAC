from __future__ import annotations

from bitgn_agent.planning.base import Planner
from bitgn_agent.schemas.agent import ActionType, AgentStep, EpisodeState, ToolCall


class DeterministicFakePlanner(Planner):
    """Детерминированный planner для smoke tests.

    Navigates the FakeMiniSandbox filesystem in a fixed order:
      1. outline("/")           → discover the workspace
      2. read("projects/atlas.md")  → find the owner employee id
      3. read("employees/e_101.md") → find the owner email
      4. respond with the answer
    """

    def plan(self, state: EpisodeState) -> AgentStep:
        read_paths = {
            e.tool_args.get("path")
            for e in state.history
            if e.tool_name == "read" and e.tool_args
        }
        has_outline = any(e.tool_name == "outline" for e in state.history)
        has_project = "projects/atlas.md" in read_paths
        has_employee = "employees/e_101.md" in read_paths

        if not has_outline:
            return AgentStep(
                current_state="Need to discover workspace structure",
                remaining_work=["read project file", "read employee file", "answer"],
                thought_summary="Starting by outlining the root to see available files.",
                action_type=ActionType.TOOL,
                tool_call=ToolCall(tool_name="outline", tool_args={"path": "/"}),
                grounding=["task_prompt"],
                confidence=0.85,
            )

        if not has_project:
            return AgentStep(
                current_state="Need project metadata",
                remaining_work=["read employee file", "answer"],
                thought_summary="Reading project file to find the owner employee id.",
                action_type=ActionType.TOOL,
                tool_call=ToolCall(tool_name="read", tool_args={"path": "projects/atlas.md"}),
                grounding=["outline"],
                confidence=0.90,
            )

        if not has_employee:
            return AgentStep(
                current_state="Need employee profile for owner",
                remaining_work=["answer"],
                thought_summary="Reading employee file to obtain the email address.",
                action_type=ActionType.TOOL,
                tool_call=ToolCall(tool_name="read", tool_args={"path": "employees/e_101.md"}),
                grounding=["outline", "read"],
                confidence=0.92,
            )

        return AgentStep(
            current_state="Enough evidence collected",
            remaining_work=[],
            thought_summary="Grounded answer from project and employee files.",
            action_type=ActionType.RESPOND,
            final_response=(
                "The owner of project Atlas is Alice Brown. "
                "Her email address is alice.brown@company.test."
            ),
            grounding=["projects/atlas.md", "employees/e_101.md"],
            confidence=0.97,
        )
