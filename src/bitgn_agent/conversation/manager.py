from __future__ import annotations

import logging

from bitgn_agent.conversation.history import HistoryCompressor
from bitgn_agent.discovery.agents_md import AgentsMdDiscovery
from bitgn_agent.execution.tool_executor import ToolExecutor
from bitgn_agent.memory.qdrant_store import QdrantMemoryStore
from bitgn_agent.observability.jsonl_logger import JsonlTraceLogger
from bitgn_agent.planning.base import Planner
from bitgn_agent.planning.planner import LLMPlanner
from bitgn_agent.planning.validator import StepValidator
from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.schemas.agent import EpisodeState
from bitgn_agent.schemas.trace import TraceEvent

logger = logging.getLogger(__name__)


class ConversationManager:
    def __init__(
        self,
        planner: Planner,
        validator: StepValidator,
        runtime: SandboxRuntime,
        logger_: JsonlTraceLogger,
        memory: QdrantMemoryStore | None = None,
        compressor: HistoryCompressor | None = None,
    ) -> None:
        self.planner = planner
        self.validator = validator
        self.runtime = runtime
        self.logger = logger_
        self.memory = memory or QdrantMemoryStore()
        self.compressor = compressor or HistoryCompressor()
        self.executor = ToolExecutor(runtime)

    def _run_discovery(self) -> None:
        """Read AGENTS.md from the workspace, extract rules/format via LLM,
        and store them in the Qdrant memory store.  Runs once per manager."""
        if self.memory.is_populated:
            logger.debug("Qdrant memory already populated — skipping discovery")
            return

        if not isinstance(self.planner, LLMPlanner):
            logger.debug("Planner is not LLMPlanner — skipping LLM-based discovery")
            return

        discovery = AgentsMdDiscovery(llm=self.planner.llm, store=self.memory)
        extraction = discovery.discover(self.runtime)
        if extraction:
            logger.info(
                "Discovery complete: %d rule(s), %d format hint(s)",
                len(extraction.rules), len(extraction.response_format),
            )

    def _inject_rules(self, state: EpisodeState) -> None:
        rules = self.memory.get_all_rules()
        if rules:
            state.injected_rules = rules
            logger.debug("Injected %d rule(s) into episode state", len(rules))

    def _inject_response_format(self, state: EpisodeState) -> None:
        fmt = self.memory.get_all_response_format()
        if fmt:
            state.response_format_hints = fmt
            logger.debug("Injected %d response-format hint(s) into episode state", len(fmt))

    def bootstrap(self, task_id: str | None = None, max_steps: int = 12) -> EpisodeState:
        start = self.runtime.start_episode(task_id)
        state = EpisodeState(
            session_id=start.session_id,
            task_id=start.task_id,
            task_prompt=start.task_prompt,
            environment_snapshot=start.environment_snapshot,
            available_tools=self.runtime.list_tools(),
            max_steps=max_steps,
        )

        self._run_discovery()

        self._inject_rules(state)

        self.logger.log(
            TraceEvent(
                session_id=state.session_id,
                task_id=state.task_id,
                step_index=0,
                phase="bootstrap",
                payload=state.model_dump(mode="json"),
            )
        )
        return state

    def run_episode(self, task_id: str | None = None, max_steps: int = 12) -> EpisodeState:
        state = self.bootstrap(task_id=task_id, max_steps=max_steps)

        while not state.done and state.step_count < state.max_steps:
            step = self.planner.plan(state)
            self.logger.log(
                TraceEvent(
                    session_id=state.session_id,
                    task_id=state.task_id,
                    step_index=state.step_count,
                    phase="plan",
                    payload=step.model_dump(mode="json"),
                )
            )

            if step.action_type.value == "respond":
                self._inject_response_format(state)

                if isinstance(self.planner, LLMPlanner) and state.response_format_hints:
                    original = step.final_response or ""
                    formatted = self.planner.reformat_response(original, state)
                    step = step.model_copy(update={"final_response": formatted})
                    self.logger.log(
                        TraceEvent(
                            session_id=state.session_id,
                            task_id=state.task_id,
                            step_index=state.step_count,
                            phase="reformat_response",
                            payload={
                                "original": original,
                                "formatted": formatted,
                                "format_hints": state.response_format_hints,
                            },
                        )
                    )

            validation = self.validator.validate(state, step)
            self.logger.log(
                TraceEvent(
                    session_id=state.session_id,
                    task_id=state.task_id,
                    step_index=state.step_count,
                    phase="validate",
                    payload=validation.model_dump(mode="json"),
                )
            )

            if not validation.approved:
                state.rejected_feedback.append(validation.feedback or validation.reason)
                state.step_count += 1
                continue

            if step.action_type.value == "tool":
                observation = self.executor.execute(step.tool_call)
                self.logger.log(
                    TraceEvent(
                        session_id=state.session_id,
                        task_id=state.task_id,
                        step_index=state.step_count,
                        phase="tool_result",
                        payload=observation.model_dump(mode="json"),
                    )
                )
                entry = self.compressor.compress_tool_step(state.step_count, step, observation)
                state.history.append(entry)
                self.logger.log(
                    TraceEvent(
                        session_id=state.session_id,
                        task_id=state.task_id,
                        step_index=state.step_count,
                        phase="history_append",
                        payload=entry.model_dump(mode="json"),
                    )
                )
                state.latest_plan = step.remaining_work
                state.step_count += 1
                continue

            submission = self.runtime.submit_response(step.final_response or "")
            state.final_response = step.final_response
            state.done = True
            self.logger.log(
                TraceEvent(
                    session_id=state.session_id,
                    task_id=state.task_id,
                    step_index=state.step_count,
                    phase="final_response",
                    payload={
                        "response": step.final_response,
                        "submission": submission.model_dump(mode="json"),
                    },
                )
            )
            state.step_count += 1

        return state
