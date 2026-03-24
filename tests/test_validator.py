from bitgn_agent.planning.validator import StepValidator
from bitgn_agent.schemas.agent import (
    ActionType,
    AgentStep,
    EpisodeState,
    HistoryEntry,
    ToolCall,
)


def make_state(**overrides) -> EpisodeState:
    defaults = dict(
        session_id="s1",
        task_id="t1",
        task_prompt="x",
        available_tools=[
            {"name": "outline"},
            {"name": "search"},
            {"name": "list"},
            {"name": "read"},
            {"name": "write"},
            {"name": "delete"},
        ],
    )
    defaults.update(overrides)
    return EpisodeState(**defaults)


def _dummy_history_entry() -> HistoryEntry:
    return HistoryEntry(
        step_index=0,
        action_type="tool",
        summary="read project file",
        tool_name="read",
        tool_args={"path": "projects/atlas.md"},
        observation_summary="Read projects/atlas.md (80 chars)",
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


def test_validator_approves_known_tool() -> None:
    state = make_state()
    step = AgentStep(
        current_state="x",
        remaining_work=[],
        thought_summary="x",
        action_type=ActionType.TOOL,
        tool_call=ToolCall(tool_name="read", tool_args={"path": "file.md"}),
    )
    result = StepValidator().validate(state, step)
    assert result.approved is True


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


def test_validator_rejects_max_steps() -> None:
    state = make_state(step_count=12, max_steps=12)
    step = AgentStep(
        current_state="x",
        remaining_work=[],
        thought_summary="x",
        action_type=ActionType.TOOL,
        tool_call=ToolCall(tool_name="read", tool_args={"path": "f.md"}),
    )
    result = StepValidator().validate(state, step)
    assert result.approved is False
    assert result.reason == "max_steps_reached"



def test_validator_approves_respond_without_format_hints() -> None:
    state = make_state(history=[_dummy_history_entry()])
    step = AgentStep(
        current_state="done",
        remaining_work=[],
        thought_summary="answering",
        action_type=ActionType.RESPOND,
        final_response="Alice Brown alice.brown@company.test",
        grounding=["projects/atlas.md"],
    )
    result = StepValidator().validate(state, step)
    assert result.approved is True


def test_validator_approves_respond_with_format_hints_and_grounding() -> None:
    state = make_state(
        history=[_dummy_history_entry()],
        response_format_hints=["always include grounding references"],
    )
    step = AgentStep(
        current_state="done",
        remaining_work=[],
        thought_summary="answering",
        action_type=ActionType.RESPOND,
        final_response="Alice Brown",
        grounding=["projects/atlas.md"],
    )
    result = StepValidator().validate(state, step)
    assert result.approved is True


def test_validator_rejects_respond_missing_grounding_when_format_requires_it() -> None:
    state = make_state(
        history=[_dummy_history_entry()],
        response_format_hints=["always include grounding references in final response"],
    )
    step = AgentStep(
        current_state="done",
        remaining_work=[],
        thought_summary="answering",
        action_type=ActionType.RESPOND,
        final_response="Alice Brown",
        grounding=[],
    )
    result = StepValidator().validate(state, step)
    assert result.approved is False
    assert result.reason == "response_format_violation"


def test_validator_rejects_empty_response_with_format_hints() -> None:
    state = make_state(
        history=[_dummy_history_entry()],
        response_format_hints=["respond concisely"],
    )
    step = AgentStep(
        current_state="done",
        remaining_work=[],
        thought_summary="answering",
        action_type=ActionType.RESPOND,
        final_response="   ",
        grounding=["read"],
    )
    result = StepValidator().validate(state, step)
    assert result.approved is False
    assert result.reason == "response_format_violation"


def test_validator_approves_when_format_hints_have_no_grounding_keyword() -> None:
    state = make_state(
        history=[_dummy_history_entry()],
        response_format_hints=["answer in one sentence"],
    )
    step = AgentStep(
        current_state="done",
        remaining_work=[],
        thought_summary="answering",
        action_type=ActionType.RESPOND,
        final_response="The owner is Alice.",
        grounding=[],
    )
    result = StepValidator().validate(state, step)
    assert result.approved is True
