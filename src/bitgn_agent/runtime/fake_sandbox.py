from __future__ import annotations

from typing import Any
from uuid import uuid4

from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.schemas.agent import ToolObservation
from bitgn_agent.schemas.runtime import EpisodeStart, FinalSubmission


class FakeBitGNSandbox(SandboxRuntime):
    """Тестовая среда без внешних зависимостей.

    Сценарий:
    - нужно узнать владельца проекта Atlas
    - затем вернуть email владельца
    """

    def __init__(self) -> None:
        self._tools = [
            {
                "name": "get_project",
                "description": "Return project metadata by project name",
                "input_schema": {"project_name": "str"},
            },
            {
                "name": "get_employee",
                "description": "Return employee profile by employee id",
                "input_schema": {"employee_id": "str"},
            },
        ]
        self._projects = {
            "Atlas": {
                "project_id": "p_atlas",
                "owner_employee_id": "e_101",
                "status": "active",
            }
        }
        self._employees = {
            "e_101": {
                "employee_id": "e_101",
                "name": "Alice Brown",
                "email": "alice.brown@company.test",
                "role": "Engineering Manager",
            }
        }
        self._prompt = "Find the email address of the owner of project Atlas."
        self._task_id = "task_atlas_owner_email"
        self._session_id = f"sess_{uuid4().hex[:8]}"
        self._submitted = False

    def start_episode(self, task_id: str | None = None) -> EpisodeStart:
        return EpisodeStart(
            session_id=self._session_id,
            task_id=task_id or self._task_id,
            task_prompt=self._prompt,
            environment_snapshot={
                "sandbox": "fake-bitgn",
                "rules": ["Use tools before answering factual queries."],
            },
        )

    def list_tools(self) -> list[dict[str, Any]]:
        return self._tools

    def execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> ToolObservation:
        if tool_name == "get_project":
            project_name = tool_args.get("project_name")
            if project_name not in self._projects:
                return ToolObservation(
                    ok=False,
                    tool_name=tool_name,
                    raw_request=tool_args,
                    raw_response={},
                    summary=f"Project {project_name!r} not found",
                    error="not_found",
                )
            payload = self._projects[project_name]
            return ToolObservation(
                ok=True,
                tool_name=tool_name,
                raw_request=tool_args,
                raw_response=payload,
                summary=f"Loaded metadata for project {project_name}",
            )

        if tool_name == "get_employee":
            employee_id = tool_args.get("employee_id")
            if employee_id not in self._employees:
                return ToolObservation(
                    ok=False,
                    tool_name=tool_name,
                    raw_request=tool_args,
                    raw_response={},
                    summary=f"Employee {employee_id!r} not found",
                    error="not_found",
                )
            payload = self._employees[employee_id]
            return ToolObservation(
                ok=True,
                tool_name=tool_name,
                raw_request=tool_args,
                raw_response=payload,
                summary=f"Loaded employee profile for {employee_id}",
            )

        return ToolObservation(
            ok=False,
            tool_name=tool_name,
            raw_request=tool_args,
            raw_response={},
            summary=f"Unknown tool: {tool_name}",
            error="unknown_tool",
        )

    def submit_response(self, final_response: str) -> FinalSubmission:
        self._submitted = True
        accepted = "alice.brown@company.test" in final_response.lower()
        return FinalSubmission(
            accepted=accepted,
            score=1.0 if accepted else 0.0,
            message="correct" if accepted else "incorrect",
            raw={"submitted": final_response},
        )
