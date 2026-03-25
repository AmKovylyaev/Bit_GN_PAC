from __future__ import annotations

from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.schemas.agent import ToolCall, ToolObservation


class ToolExecutor:
    def __init__(self, runtime: SandboxRuntime) -> None:
        self.runtime = runtime

    def execute(self, tool_call: ToolCall) -> ToolObservation:
        return self.runtime.execute_tool(tool_call.tool_name, tool_call.tool_args)
