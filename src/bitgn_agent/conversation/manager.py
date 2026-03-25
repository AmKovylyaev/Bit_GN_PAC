from __future__ import annotations

from bitgn_agent.conversation.history import HistoryCompressor
from bitgn_agent.execution.tool_executor import ToolExecutor
from bitgn_agent.observability.jsonl_logger import JsonlTraceLogger
from bitgn_agent.planning.base import Planner
from bitgn_agent.planning.validator import StepValidator
from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.schemas.agent import EpisodeState
from bitgn_agent.schemas.trace import TraceEvent


class ConversationManager:
    def __init__(
        self,
        planner: Planner,
        validator: StepValidator,
        runtime: SandboxRuntime,
        logger: JsonlTraceLogger,
        compressor: HistoryCompressor | None = None,
    ) -> None:
        self.planner = planner
        self.validator = validator
        self.runtime = runtime
        self.logger = logger
        self.compressor = compressor or HistoryCompressor()
        self.executor = ToolExecutor(runtime)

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
