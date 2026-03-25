from __future__ import annotations

from bitgn_agent.planning.base import Planner
from bitgn_agent.schemas.agent import ActionType, AgentStep, EpisodeState, ToolCall


class DeterministicFakePlanner(Planner):
    """Детерминированный planner для smoke tests.

    Логика:
    1. Если нет сведений о проекте Atlas -> get_project
    2. Если project есть, но нет employee -> get_employee
    3. Иначе respond
    """

    def plan(self, state: EpisodeState) -> AgentStep:
        observed_project = None
        observed_employee = None
        for entry in state.history:
            if entry.tool_name == "get_project" and entry.tool_args:
                observed_project = entry
            if entry.tool_name == "get_employee" and entry.tool_args:
                observed_employee = entry

        if observed_project is None:
            return AgentStep(
                current_state="Need project metadata first",
                remaining_work=["find owner employee id", "fetch employee profile", "answer"],
                thought_summary="Project owner email cannot be answered safely without reading project metadata.",
                action_type=ActionType.TOOL,
                tool_call=ToolCall(tool_name="get_project", tool_args={"project_name": "Atlas"}),
                grounding=["task_prompt"],
                confidence=0.88,
            )

        if observed_employee is None:
            employee_id = None
            for entry in state.history:
                if entry.tool_name == "get_project" and entry.observation_summary:
                    # fake planner knows scenario; in real case this comes from observation memory
                    employee_id = "e_101"
            return AgentStep(
                current_state="Need employee profile for owner",
                remaining_work=["fetch employee profile", "answer"],
                thought_summary="I have the owner employee id and need the employee profile to obtain the email.",
                action_type=ActionType.TOOL,
                tool_call=ToolCall(tool_name="get_employee", tool_args={"employee_id": employee_id or "e_101"}),
                grounding=["get_project"],
                confidence=0.92,
            )

        return AgentStep(
            current_state="Enough evidence collected",
            remaining_work=[],
            thought_summary="The owner email has been grounded through project and employee lookup.",
            action_type=ActionType.RESPOND,
            final_response="The owner of project Atlas is Alice Brown. Her email address is alice.brown@company.test.",
            grounding=["get_project", "get_employee"],
            confidence=0.97,
        )
