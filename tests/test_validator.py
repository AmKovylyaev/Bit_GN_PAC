from bitgn_agent.planning.validator import StepValidator
from bitgn_agent.schemas.agent import ActionType, AgentStep, EpisodeState, ToolCall


def make_state() -> EpisodeState:
    return EpisodeState(
        session_id="s1",
        task_id="t1",
        task_prompt="x",
        available_tools=[{"name": "get_project"}],
    )


def test_validator_rejects_unknown_tool() -> None:
    state = make_state()
    step = AgentStep(
        current_state="x",
        remaining_work=[],
        thought_summary="x",
        action_type=ActionType.TOOL,
        tool_call=ToolCall(tool_name="unknown", tool_args={}),
    )
    result = StepValidator().validate(state, step)
    assert result.approved is False
    assert result.reason == "unknown_tool"


def test_validator_rejects_ungrounded_respond() -> None:
    state = make_state()
    step = AgentStep(
        current_state="x",
        remaining_work=[],
        thought_summary="x",
        action_type=ActionType.RESPOND,
        final_response="answer",
    )
    result = StepValidator().validate(state, step)
    assert result.approved is False
    assert result.reason == "ungrounded_response"
