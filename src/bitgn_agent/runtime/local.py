"""Runtime backed by the real local filesystem.

Provides the same six-tool surface as ``FakeMiniSandbox`` (outline, search,
list, read, write, delete) but operates on real files inside a configurable
*workspace_root* directory.  All paths are sandboxed — the agent cannot
escape *workspace_root*.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.runtime.fake_sandbox import TOOL_DEFINITIONS
from bitgn_agent.schemas.agent import ToolObservation
from bitgn_agent.schemas.runtime import EpisodeStart, FinalSubmission


def _extract_headers(text: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"^# (.+)$", text, re.MULTILINE)]


class LocalFilesystemRuntime(SandboxRuntime):
    """Agent runtime backed by a real directory on disk.

    The tool surface matches the BitGN MiniRuntime so the same planner
    works both in the sandbox benchmark and as a local assistant.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        task_prompt: str = "How can I help you?",
        task_id: str | None = None,
    ) -> None:
        self._root = Path(workspace_root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._task_prompt = task_prompt
        self._task_id = task_id or f"task_{uuid4().hex[:8]}"
        self._session_id = f"sess_{uuid4().hex[:8]}"

    def _safe(self, rel_path: str) -> Path:
        """Resolve *rel_path* under workspace root; raise on escape attempt."""
        resolved = (self._root / rel_path.lstrip("/")).resolve()
        if not str(resolved).startswith(str(self._root)):
            raise PermissionError(f"Path escapes workspace: {rel_path}")
        return resolved


    def start_episode(self, task_id: str | None = None) -> EpisodeStart:
        return EpisodeStart(
            session_id=self._session_id,
            task_id=task_id or self._task_id,
            task_prompt=self._task_prompt,
            environment_snapshot={
                "runtime": "local_filesystem",
                "workspace": str(self._root),
            },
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
        try:
            return handler(tool_args)
        except PermissionError as exc:
            return ToolObservation(
                ok=False, tool_name=tool_name, raw_request=tool_args,
                raw_response={}, summary=str(exc), error="permission_denied",
            )

    def submit_response(self, final_response: str) -> FinalSubmission:
        return FinalSubmission(
            accepted=True,
            score=None,
            message="Response recorded.",
            raw={"submitted": final_response},
        )



    def _outline(self, args: dict[str, Any]) -> ToolObservation:
        path = args.get("path", "/")
        target = self._safe(path)
        if not target.exists():
            return ToolObservation(
                ok=False, tool_name="outline", raw_request=args,
                raw_response={}, summary=f"Path not found: {path}",
                error="not_found",
            )

        folders: list[str] = []
        file_entries: list[dict[str, Any]] = []
        if target.is_dir():
            for child in sorted(target.iterdir()):
                rel = str(child.relative_to(self._root))
                if child.is_dir():
                    folders.append(rel)
                elif child.is_file():
                    try:
                        text = child.read_text(errors="replace")
                        headers = _extract_headers(text)
                    except Exception:
                        headers = []
                    file_entries.append({"path": rel, "headers": headers})
        else:
            try:
                text = target.read_text(errors="replace")
                headers = _extract_headers(text)
            except Exception:
                headers = []
            file_entries.append({
                "path": str(target.relative_to(self._root)),
                "headers": headers,
            })

        return ToolObservation(
            ok=True, tool_name="outline", raw_request=args,
            raw_response={"path": path, "folders": folders, "files": file_entries},
            summary=f"Outline {path}: {len(file_entries)} file(s), {len(folders)} folder(s)",
        )

    def _search(self, args: dict[str, Any]) -> ToolObservation:
        pattern = args.get("pattern", "")
        count = min(args.get("count", 5), 50)
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            return ToolObservation(
                ok=False, tool_name="search", raw_request=args,
                raw_response={}, summary=f"Invalid regex: {pattern}",
                error="invalid_regex",
            )

        snippets: list[dict[str, Any]] = []
        for dirpath, _, filenames in os.walk(self._root):
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                rel = str(fpath.relative_to(self._root))
                try:
                    for i, line in enumerate(fpath.read_text(errors="replace").splitlines()):
                        if regex.search(line):
                            snippets.append({"file": rel, "match": line, "line": i})
                            if len(snippets) >= count:
                                break
                except Exception:
                    continue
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
        path = args.get("path", "/")
        target = self._safe(path)
        if not target.is_dir():
            return ToolObservation(
                ok=False, tool_name="list", raw_request=args,
                raw_response={}, summary=f"Not a directory: {path}",
                error="not_found",
            )

        folders: list[str] = []
        files: list[str] = []
        for child in sorted(target.iterdir()):
            rel = str(child.relative_to(self._root))
            if child.is_dir():
                folders.append(rel)
            elif child.is_file():
                files.append(rel)

        return ToolObservation(
            ok=True, tool_name="list", raw_request=args,
            raw_response={"folders": folders, "files": files},
            summary=f"Listed {len(files)} file(s), {len(folders)} folder(s)",
        )

    def _read(self, args: dict[str, Any]) -> ToolObservation:
        path = args.get("path", "")
        target = self._safe(path)
        if not target.is_file():
            return ToolObservation(
                ok=False, tool_name="read", raw_request=args,
                raw_response={}, summary=f"File not found: {path}",
                error="not_found",
            )
        content = target.read_text(errors="replace")
        return ToolObservation(
            ok=True, tool_name="read", raw_request=args,
            raw_response={"path": str(target.relative_to(self._root)), "content": content},
            summary=f"Read {path} ({len(content)} chars)",
        )

    def _write(self, args: dict[str, Any]) -> ToolObservation:
        path = args.get("path", "")
        content = args.get("content", "")
        target = self._safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return ToolObservation(
            ok=True, tool_name="write", raw_request=args,
            raw_response={}, summary=f"Wrote {path}",
        )

    def _delete(self, args: dict[str, Any]) -> ToolObservation:
        path = args.get("path", "")
        target = self._safe(path)
        if target.is_file():
            target.unlink()
        return ToolObservation(
            ok=True, tool_name="delete", raw_request=args,
            raw_response={}, summary=f"Deleted {path}",
        )
