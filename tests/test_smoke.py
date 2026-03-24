from pathlib import Path

from bitgn_agent.evaluation.runner import run_fake_episode
from bitgn_agent.observability.replay import read_trace


def test_fake_episode_runs_end_to_end(tmp_path: Path) -> None:
    log_path = tmp_path / "episode.jsonl"
    final_response, step_count = run_fake_episode(log_path)

    assert final_response is not None
    assert "alice.brown@company.test" in final_response
    assert step_count >= 3

    events = read_trace(log_path)
    phases = [event["phase"] for event in events]
    assert "bootstrap" in phases
    assert "plan" in phases
    assert "validate" in phases
    assert "tool_result" in phases
    assert "history_append" in phases
    assert "final_response" in phases


def test_fake_episode_uses_mini_runtime_tools(tmp_path: Path) -> None:
    """The episode should use outline + read tools from the mini-runtime surface."""
    log_path = tmp_path / "episode.jsonl"
    run_fake_episode(log_path)

    events = read_trace(log_path)
    tool_results = [e for e in events if e["phase"] == "tool_result"]
    tool_names = [e["payload"]["tool_name"] for e in tool_results]
    assert "outline" in tool_names
    assert "read" in tool_names


def test_bootstrap_state_has_new_fields(tmp_path: Path) -> None:
    """EpisodeState must carry the new injected_rules / response_format_hints
    fields (defaulting to empty lists when discovery is skipped)."""
    log_path = tmp_path / "episode.jsonl"
    run_fake_episode(log_path)

    events = read_trace(log_path)
    bootstrap_event = next(e for e in events if e["phase"] == "bootstrap")
    payload = bootstrap_event["payload"]
    assert "injected_rules" in payload
    assert "response_format_hints" in payload
    assert isinstance(payload["injected_rules"], list)
    assert isinstance(payload["response_format_hints"], list)
