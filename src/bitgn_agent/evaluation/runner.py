from __future__ import annotations

from pathlib import Path

from bitgn_agent.conversation.manager import ConversationManager
from bitgn_agent.observability.jsonl_logger import JsonlTraceLogger
from bitgn_agent.planning.fake_planner import DeterministicFakePlanner
from bitgn_agent.planning.validator import StepValidator
from bitgn_agent.runtime.fake_sandbox import FakeBitGNSandbox


def run_fake_episode(log_path: str | Path) -> tuple[str | None, int]:
    runtime = FakeBitGNSandbox()
    logger = JsonlTraceLogger(log_path)
    manager = ConversationManager(
        planner=DeterministicFakePlanner(),
        validator=StepValidator(),
        runtime=runtime,
        logger=logger,
    )
    state = manager.run_episode()
    return state.final_response, state.step_count
