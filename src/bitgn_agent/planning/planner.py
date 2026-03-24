from __future__ import annotations

import json
import logging
import time
from typing import Any

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from bitgn_agent.llm.openrouter_factory import build_openrouter_chat_model
from bitgn_agent.planning.base import Planner
from bitgn_agent.schemas.agent import ActionType, AgentStep, EpisodeState, ToolCall

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a precise and helpful personal assistant.
Your goal: solve the given task by calling the available tools to collect \
grounded evidence, then produce a precise final response.

Strategy:
- Read the task prompt carefully; identify what information is needed.
- Review the conversation history and environment snapshot to avoid redundant work.
- Pick the most informative tool call at each step; never guess when a tool can confirm.
- If a previous step was rejected, read the feedback and adjust your plan.
- When you have enough grounded evidence, respond with action_type "respond".
- Keep final responses concise and factual — include only what the task asks for.
- Set confidence honestly based on evidence quality.

General rules:
- Only use tools listed in the available tools.
- Do not repeat the same tool call with identical arguments.
- Do not respond before gathering evidence via at least one tool call.
- If you are close to the step limit, produce the best response you can from what you have.
{environment_rules}
{format_instructions}"""

ENVIRONMENT_RULES_BLOCK = """
IMPORTANT — Environment-specific rules (from AGENTS.md):
{rules_text}
You MUST follow every rule above. They override any conflicting default behaviour."""

HUMAN_TEMPLATE = """\
Task: {task_prompt}

Available tools:
{tools_json}

Conversation history:
{history_json}

Current plan (remaining work): {latest_plan}

Rejected feedback from validator: {rejected_feedback}

Environment snapshot:
{environment_snapshot}

Step {step_count} of {max_steps}. Decide your next action."""

RESPONSE_FORMAT_BLOCK = """
RESPONSE FORMAT REQUIREMENTS — follow these exactly when writing your final_response:
{format_text}
Your final_response MUST comply with every requirement above."""

REFORMAT_SYSTEM = """\
You are a response formatter. You are given an agent's draft answer and a set of
response-format rules. Rewrite the answer so it strictly follows every format rule.
Do NOT add information that is not in the draft. Do NOT remove grounded facts.
Return ONLY the formatted answer text — no JSON, no wrapper.
{format_rules}"""

REFORMAT_HUMAN = """\
Draft answer:
{draft}

Task:
{task_prompt}"""


def _serialize(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


class LLMPlanner(Planner):
    """LLM-based planner for Bit_GN PAC-1 Sandbox benchmark.

    Reads ``injected_rules`` and ``response_format_hints`` from
    :class:`EpisodeState` to adapt behaviour per-environment.
    """

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b:free",
        temperature: float = 0.0,
        max_retries: int = 4,
        retry_base_delay: float = 5.0,
    ) -> None:
        self.llm = build_openrouter_chat_model(model=model_name, temperature=temperature)
        self.parser = PydanticOutputParser(pydantic_object=AgentStep)
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

    def _build_prompt(self, state: EpisodeState) -> ChatPromptTemplate:
        system = SYSTEM_PROMPT
        human = HUMAN_TEMPLATE

        if state.response_format_hints:
            format_text = "\n".join(f"- {h}" for h in state.response_format_hints)
            human += RESPONSE_FORMAT_BLOCK.format(format_text=format_text)

        return ChatPromptTemplate.from_messages(
            [("system", system), ("human", human)],
        )

    def _build_invoke_kwargs(self, state: EpisodeState) -> dict[str, Any]:
        if state.injected_rules:
            rules_text = "\n".join(f"- {r}" for r in state.injected_rules)
            env_rules = ENVIRONMENT_RULES_BLOCK.format(rules_text=rules_text)
        else:
            env_rules = ""

        return {
            "format_instructions": self.parser.get_format_instructions(),
            "environment_rules": env_rules,
            "task_prompt": state.task_prompt,
            "tools_json": _serialize(state.available_tools),
            "history_json": _serialize([h.model_dump(mode="json") for h in state.history]),
            "latest_plan": _serialize(state.latest_plan),
            "rejected_feedback": _serialize(state.rejected_feedback),
            "environment_snapshot": _serialize(state.environment_snapshot),
            "step_count": state.step_count + 1,
            "max_steps": state.max_steps,
        }

    @staticmethod
    def _is_rate_limit(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "429" in msg or "rate limit" in msg or "rate-limited" in msg

    def plan(self, state: EpisodeState) -> AgentStep:
        prompt = self._build_prompt(state)
        chain = prompt | self.llm | self.parser
        kwargs = self._build_invoke_kwargs(state)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                step: AgentStep = chain.invoke(kwargs)
                logger.debug("LLMPlanner produced step on attempt %d: %s", attempt, step.action_type)
                return step
            except Exception as exc:
                last_error = exc
                logger.warning("LLMPlanner parse attempt %d/%d failed: %s", attempt, self.max_retries, exc)

                if attempt < self.max_retries and self._is_rate_limit(exc):
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    logger.info("Rate-limited, waiting %.1fs before retry...", delay)
                    time.sleep(delay)

        logger.error("LLMPlanner exhausted retries, using fallback. Last error: %s", last_error)
        return self._fallback(state)

    def reformat_response(self, draft: str, state: EpisodeState) -> str:
        """Re-pass a draft answer through the LLM with response-format rules
        so the final submission matches the expected shape."""
        if not state.response_format_hints:
            return draft

        format_rules = "\n".join(f"- {h}" for h in state.response_format_hints)
        prompt = ChatPromptTemplate.from_messages([
            ("system", REFORMAT_SYSTEM.format(format_rules=format_rules)),
            ("human", REFORMAT_HUMAN),
        ])
        chain = prompt | self.llm
        try:
            result = chain.invoke({"draft": draft, "task_prompt": state.task_prompt})
            text = result.content if hasattr(result, "content") else str(result)
            logger.info("Reformatted response: %r -> %r", draft, text.strip())
            return text.strip()
        except Exception as exc:
            logger.warning("Reformat failed, using original draft: %s", exc)
            return draft

    _SAFE_FALLBACK_TOOLS_INITIAL = [
        ("outline", {"path": "/"}),
        ("list", {"path": "/"}),
    ]

    @staticmethod
    def _extract_file_paths(state: EpisodeState) -> list[str]:
        """Pull file paths from previous tool observations."""
        import re
        paths: list[str] = []
        for entry in state.history:
            summary = entry.observation_summary or ""
            paths.extend(re.findall(r"(/[\w./_-]+\.[\w]+)", summary))
            if entry.tool_args:
                for val in entry.tool_args.values():
                    if isinstance(val, str) and "/" in val and "." in val:
                        paths.append(val)
        return list(dict.fromkeys(paths))

    @staticmethod
    def _fallback(state: EpisodeState) -> AgentStep:
        tool_names = state.tool_names()
        used_tools = {e.tool_name for e in state.history if e.tool_name}

        if tool_names:
            for name, args in LLMPlanner._SAFE_FALLBACK_TOOLS_INITIAL:
                if name in tool_names and name not in used_tools:
                    return AgentStep(
                        current_state="LLM unavailable; falling back to safe tool",
                        remaining_work=["collect evidence", "respond"],
                        thought_summary=f"Parsing failed — invoking '{name}' to gather initial evidence.",
                        action_type=ActionType.TOOL,
                        tool_call=ToolCall(tool_name=name, tool_args=args),
                        grounding=["fallback"],
                        confidence=0.3,
                    )

            if "read" in tool_names and "read" not in used_tools:
                file_paths = LLMPlanner._extract_file_paths(state)
                if file_paths:
                    return AgentStep(
                        current_state="LLM unavailable; reading discovered file",
                        remaining_work=["respond"],
                        thought_summary=f"Parsing failed — reading '{file_paths[0]}'.",
                        action_type=ActionType.TOOL,
                        tool_call=ToolCall(tool_name="read", tool_args={"path": file_paths[0]}),
                        grounding=["fallback"],
                        confidence=0.3,
                    )

            if "search" in tool_names and "search" not in used_tools:
                query = state.task_prompt.split()[:3]
                pattern = ".*".join(query) if query else ".*"
                return AgentStep(
                    current_state="LLM unavailable; searching for relevant content",
                    remaining_work=["respond"],
                    thought_summary=f"Parsing failed — searching with pattern derived from task.",
                    action_type=ActionType.TOOL,
                    tool_call=ToolCall(tool_name="search", tool_args={"pattern": pattern}),
                    grounding=["fallback"],
                    confidence=0.25,
                )

        grounding = list(used_tools) if used_tools else ["fallback"]
        observations = "\n".join(
            f"[{e.tool_name}] {e.observation_summary}" for e in state.history if e.observation_summary
        )
        return AgentStep(
            current_state="LLM unavailable; responding with collected evidence",
            remaining_work=[],
            thought_summary="Parsing failed — compiling best-effort answer from observations.",
            action_type=ActionType.RESPOND,
            final_response=observations or "LLM is temporarily unavailable (rate-limited). Please try again in a minute.",
            grounding=grounding,
            confidence=0.2,
        )
