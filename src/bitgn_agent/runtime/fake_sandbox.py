from __future__ import annotations

import re
from typing import Any
from uuid import uuid4

from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.schemas.agent import ToolObservation
from bitgn_agent.schemas.runtime import EpisodeStart, FinalSubmission

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "outline",
        "description": "Non-recursive tree view of a folder or file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "search",
        "description": "Search workspace files by regex pattern.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string", "default": "/"},
                "count": {"type": "integer", "default": 5},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "list",
        "description": "List immediate folders and files at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "read",
        "description": "Read the full content of a file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write",
        "description": "Write content to a file (creates or overwrites).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "delete",
        "description": "Delete a file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]

DEFAULT_FILES: dict[str, str] = {
    "AGENTS.MD": (
        "# Agents\n\n"
        "You are a personal business assistant, helpful and precise.\n\n"
        "- always reference (ground) in final response all files that "
        "contributed to the answer\n"
        "- Clearly report when tasks are done\n"
    ),
    "projects/atlas.md": (
        "# Project Atlas\n\n"
        "- status: active\n"
        "- owner_employee_id: e_101\n"
    ),
    "employees/e_101.md": (
        "# Alice Brown\n\n"
        "- employee_id: e_101\n"
        "- email: alice.brown@company.test\n"
        "- role: Engineering Manager\n"
    ),
}


def _norm(path: str) -> str:
    p = path.strip().strip("/")
    return p if p else "/"


def _extract_headers(content: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"^# (.+)$", content, re.MULTILINE)]


class FakeMiniSandbox(SandboxRuntime):
    """In-memory fake that mirrors the real BitGN MiniRuntime tool surface.

    Ships with a small filesystem containing AGENTS.MD, a project file and
    an employee file so that deterministic planners can drive end-to-end
    episodes without network access.
    """

    def __init__(
        self,
        files: dict[str, str] | None = None,
        task_prompt: str = "Find the email address of the owner of project Atlas.",
        task_id: str = "task_atlas_owner_email",
        expected_answer: str = "alice.brown@company.test",
    ) -> None:
        self._files: dict[str, str] = dict(DEFAULT_FILES if files is None else files)
        self._task_prompt = task_prompt
        self._task_id = task_id
        self._expected = expected_answer
        self._session_id = f"sess_{uuid4().hex[:8]}"
        self._submitted = False

    def start_episode(self, task_id: str | None = None) -> EpisodeStart:
        return EpisodeStart(
            session_id=self._session_id,
            task_id=task_id or self._task_id,
            task_prompt=self._task_prompt,
            environment_snapshot={"sandbox": "fake-mini"},
        )

    def list_tools(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    def execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> ToolObservation:
        dispatch = {
            "outline": self._outline,
            "search": self._search,
            "list": self._list,
            "read": self._read,
            "write": self._write,
            "delete": self._delete,
        }
        handler = dispatch.get(tool_name)
        if handler is None:
            return ToolObservation(
                ok=False, tool_name=tool_name, raw_request=tool_args,
                raw_response={}, summary=f"Unknown tool: {tool_name}",
                error="unknown_tool",
            )
        return handler(tool_args)

    def _folder_children(self, prefix: str) -> tuple[list[str], list[str]]:
        folders: set[str] = set()
        files: list[str] = []
        for fpath in sorted(self._files):
            if prefix == "/":
                rel = fpath
            elif fpath.startswith(prefix + "/"):
                rel = fpath[len(prefix) + 1:]
            else:
                continue

            if "/" in rel:
                folders.add(rel.split("/", 1)[0] if prefix == "/" else prefix + "/" + rel.split("/", 1)[0])
            else:
                files.append(fpath)
        return sorted(folders), files

    def _outline(self, args: dict[str, Any]) -> ToolObservation:
        path = _norm(args.get("path", "/"))
        folders, file_paths = self._folder_children(path)
        file_entries = []
        for fp in file_paths:
            headers = _extract_headers(self._files[fp])
            file_entries.append({"path": fp, "headers": headers})
        response = {"path": path if path != "/" else "/", "folders": folders, "files": file_entries}
        return ToolObservation(
            ok=True, tool_name="outline", raw_request=args,
            raw_response=response,
            summary=f"Outline {path}: {len(file_entries)} file(s), {len(folders)} folder(s)",
        )

    def _search(self, args: dict[str, Any]) -> ToolObservation:
        pattern = args.get("pattern", "")
        count = min(args.get("count", 5), 10)
        snippets: list[dict[str, Any]] = []
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            return ToolObservation(
                ok=False, tool_name="search", raw_request=args,
                raw_response={}, summary=f"Invalid regex: {pattern}",
                error="invalid_regex",
            )
        for fpath, content in sorted(self._files.items()):
            for i, line in enumerate(content.splitlines()):
                if regex.search(line):
                    snippets.append({"file": fpath, "match": line, "line": i})
                    if len(snippets) >= count:
                        break
            if len(snippets) >= count:
                break
        return ToolObservation(
            ok=True, tool_name="search", raw_request=args,
            raw_response={"snippets": snippets},
            summary=f"Search returned {len(snippets)} snippet(s)",
        )

    def _list(self, args: dict[str, Any]) -> ToolObservation:
        path = _norm(args.get("path", "/"))
        folders, file_paths = self._folder_children(path)
        return ToolObservation(
            ok=True, tool_name="list", raw_request=args,
            raw_response={"folders": folders, "files": file_paths},
            summary=f"Listed {len(file_paths)} file(s), {len(folders)} folder(s)",
        )

    def _read(self, args: dict[str, Any]) -> ToolObservation:
        path = _norm(args.get("path", ""))
        if path not in self._files:
            return ToolObservation(
                ok=False, tool_name="read", raw_request=args,
                raw_response={}, summary=f"File not found: {path}",
                error="not_found",
            )
        content = self._files[path]
        return ToolObservation(
            ok=True, tool_name="read", raw_request=args,
            raw_response={"path": path, "content": content},
            summary=f"Read {path} ({len(content)} chars)",
        )

    def _write(self, args: dict[str, Any]) -> ToolObservation:
        path = _norm(args.get("path", ""))
        content = args.get("content", "")
        self._files[path] = content
        return ToolObservation(
            ok=True, tool_name="write", raw_request=args,
            raw_response={}, summary=f"Wrote {path}",
        )

    def _delete(self, args: dict[str, Any]) -> ToolObservation:
        path = _norm(args.get("path", ""))
        if path in self._files:
            del self._files[path]
        return ToolObservation(
            ok=True, tool_name="delete", raw_request=args,
            raw_response={}, summary=f"Deleted {path}",
        )

    def submit_response(self, final_response: str) -> FinalSubmission:
        self._submitted = True
        accepted = self._expected.lower() in final_response.lower()
        return FinalSubmission(
            accepted=accepted,
            score=1.0 if accepted else 0.0,
            message="correct" if accepted else "incorrect",
            raw={"submitted": final_response},
        )
