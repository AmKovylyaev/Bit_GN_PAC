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
