from __future__ import annotations

from collections import Counter

from bitgn_agent.schemas.agent import ActionType, AgentStep, EpisodeState, ValidationResult


class StepValidator:
    def __init__(self, max_duplicate_tool_calls: int = 2) -> None:
        self.max_duplicate_tool_calls = max_duplicate_tool_calls

    def validate(self, state: EpisodeState, step: AgentStep) -> ValidationResult:
        if state.step_count >= state.max_steps:
            return ValidationResult(
                approved=False,
                reason="max_steps_reached",
                feedback="Stop planning and produce the best grounded final response you can.",
            )

        if step.action_type == ActionType.TOOL:
            assert step.tool_call is not None
            if step.tool_call.tool_name not in state.tool_names():
                return ValidationResult(
                    approved=False,
                    reason="unknown_tool",
                    feedback=f"Tool {step.tool_call.tool_name!r} is not available in this sandbox.",
                )

            key = (step.tool_call.tool_name, tuple(sorted(step.tool_call.tool_args.items())))
            seen = Counter(
                (h.tool_name, tuple(sorted((h.tool_args or {}).items())))
                for h in state.history
                if h.tool_name is not None
            )
            if seen[key] >= self.max_duplicate_tool_calls:
                return ValidationResult(
                    approved=False,
                    reason="duplicate_tool_loop",
                    feedback="This tool call repeats too many times. Use previous observations or choose another action.",
                )

        if step.action_type == ActionType.RESPOND:
            if not state.history:
                return ValidationResult(
                    approved=False,
                    reason="ungrounded_response",
                    feedback="Do not answer before collecting evidence through tools.",
                )

            if state.response_format_hints:
                fmt_feedback = self._check_response_format(step, state.response_format_hints)
                if fmt_feedback:
                    return ValidationResult(
                        approved=False,
                        reason="response_format_violation",
                        feedback=fmt_feedback,
                    )

        return ValidationResult(approved=True, reason="approved")

    @staticmethod
    def _check_response_format(step: AgentStep, hints: list[str]) -> str | None:
        response = (step.final_response or "").strip()
        if not response:
            return "final_response is empty but response_format rules require content."

        if not step.grounding:
            for hint in hints:
                lower = hint.lower()
                if "ground" in lower or "reference" in lower or "ref" in lower:
                    return (
                        "Response format requires grounding references but none were provided. "
                        f"Format rule: {hint!r}"
                    )

        return None
