from __future__ import annotations

import json
import logging
import os
from typing import Any

from bitgn_agent.runtime.base import SandboxRuntime
from bitgn_agent.schemas.agent import ToolObservation
from bitgn_agent.schemas.runtime import EpisodeStart, FinalSubmission

logger = logging.getLogger(__name__)

BENCHMARK_ID = "bitgn/sandbox"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "outline",
        "description": "Non-recursive tree view of a folder or file. Returns folders, files and their top-level markdown headings.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Folder or file path. '/' for workspace root."}},
            "required": ["path"],
        },
    },
    {
        "name": "search",
        "description": "Search workspace files by regex pattern. Returns matching snippets with file path, line number and context.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "POSIX regular expression."},
                "path": {"type": "string", "description": "Scope path (default '/').", "default": "/"},
                "count": {"type": "integer", "description": "Max snippets (1-10).", "default": 5},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "list",
        "description": "List immediate folders and files at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Directory path."}},
            "required": ["path"],
        },
    },
    {
        "name": "read",
        "description": "Read the full content of a file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path to read."}},
            "required": ["path"],
        },
    },
    {
        "name": "write",
        "description": "Write content to a file (creates or overwrites).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path."},
                "content": {"type": "string", "description": "File content to write."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "delete",
        "description": "Delete a file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path to delete."}},
            "required": ["path"],
        },
    },
]


def _import_bitgn_sdk() -> tuple:
    """Lazy-import the BitGN ConnectRPC SDK.

    Raises ImportError with install instructions when the optional
    ``bitgn`` extra is not installed.
    """
    try:
        from google.protobuf.json_format import MessageToDict

        from bitgn.harness_connect import HarnessServiceClientSync
        from bitgn.harness_pb2 import (
            EndTrialRequest,
            StartPlaygroundRequest,
            StatusRequest,
        )
        from bitgn.vm.mini_connect import MiniRuntimeClientSync
        from bitgn.vm.mini_pb2 import (
            AnswerRequest,
            DeleteRequest,
            ListRequest,
            OutlineRequest,
            ReadRequest,
            SearchRequest,
            WriteRequest,
        )
        from connectrpc.errors import ConnectError
    except ImportError as exc:
        raise ImportError(
            "BitGN SDK not installed. Install with: pip install -e '.[bitgn]'  "
            "(requires the Buf registry: https://buf.build/gen/python)"
        ) from exc

    return (
        MessageToDict,
        HarnessServiceClientSync, StatusRequest, StartPlaygroundRequest,
        EndTrialRequest,
        MiniRuntimeClientSync,
        OutlineRequest, SearchRequest, ListRequest, ReadRequest,
        WriteRequest, DeleteRequest, AnswerRequest,
        ConnectError,
    )


class BitGNSandboxRuntime(SandboxRuntime):
    """Connects to the real BitGN Sandbox benchmark via ConnectRPC.

    Wraps HarnessService (control plane) and MiniRuntime (per-trial file VM)
    behind the SandboxRuntime interface used by ConversationManager.

    Requires the ``bitgn`` optional extra:
        pip install -e '.[bitgn]'
    """

    def __init__(
        self,
        benchmark_id: str = BENCHMARK_ID,
        benchmark_host: str | None = None,
    ) -> None:
        (
            self._MessageToDict,
            HarnessServiceClientSync, StatusRequest, _StartPlaygroundRequest,
            _EndTrialRequest,
            _MiniRuntimeClientSync,
            self._OutlineRequest, self._SearchRequest, self._ListRequest,
            self._ReadRequest, self._WriteRequest, self._DeleteRequest,
            self._AnswerRequest,
            self._ConnectError,
        ) = _import_bitgn_sdk()

        self._StartPlaygroundRequest = _StartPlaygroundRequest
        self._EndTrialRequest = _EndTrialRequest
        self._MiniRuntimeClientSync = _MiniRuntimeClientSync

        self.benchmark_id = benchmark_id
        self.benchmark_host = benchmark_host or os.getenv("BENCHMARK_HOST", "https://api.bitgn.com")
        self.harness = HarnessServiceClientSync(self.benchmark_host)

        self._trial_id: str | None = None
        self._vm: Any = None

        status = self.harness.status(StatusRequest())
        logger.info("Connected to BitGN: status=%s version=%s", status.status, status.version)

    def _proto_to_dict(self, msg: Any) -> dict[str, Any]:
        return self._MessageToDict(msg, preserving_proto_field_name=True)

    def start_episode(self, task_id: str | None = None) -> EpisodeStart:
        if task_id is None:
            raise ValueError("task_id is required for BitGN sandbox — pass a concrete task (e.g. 't01')")

        trial = self.harness.start_playground(
            self._StartPlaygroundRequest(
                benchmark_id=self.benchmark_id,
                task_id=task_id,
            )
        )
        self._trial_id = trial.trial_id
        self._vm = self._MiniRuntimeClientSync(trial.harness_url)

        logger.info(
            "Started playground trial=%s task=%s harness_url=%s",
            trial.trial_id, task_id, trial.harness_url,
        )

        return EpisodeStart(
            session_id=trial.trial_id,
            task_id=task_id,
            task_prompt=trial.instruction,
            environment_snapshot={
                "benchmark_id": self.benchmark_id,
                "trial_id": trial.trial_id,
                "harness_url": trial.harness_url,
            },
        )

    def list_tools(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    def execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> ToolObservation:
        if self._vm is None:
            return ToolObservation(
                ok=False,
                tool_name=tool_name,
                raw_request=tool_args,
                raw_response={},
                summary="No active trial — call start_episode first.",
                error="no_trial",
            )

        try:
            result = self._dispatch(tool_name, tool_args)
            response_dict = self._proto_to_dict(result) if result is not None else {}
            summary = self._summarize(tool_name, response_dict)
            return ToolObservation(
                ok=True,
                tool_name=tool_name,
                raw_request=tool_args,
                raw_response=response_dict,
                summary=summary,
            )
        except self._ConnectError as exc:
            logger.warning("Tool %s failed: %s %s", tool_name, exc.code, exc.message)
            return ToolObservation(
                ok=False,
                tool_name=tool_name,
                raw_request=tool_args,
                raw_response={},
                summary=f"{exc.code}: {exc.message}",
                error=str(exc.code),
            )
        except Exception as exc:
            logger.exception("Unexpected error executing tool %s", tool_name)
            return ToolObservation(
                ok=False,
                tool_name=tool_name,
                raw_request=tool_args,
                raw_response={},
                summary=str(exc),
                error="internal_error",
            )

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> Any:
        vm = self._vm
        assert vm is not None

        if tool_name == "outline":
            return vm.outline(self._OutlineRequest(path=args.get("path", "/")))
        if tool_name == "search":
            return vm.search(self._SearchRequest(
                path=args.get("path", "/"),
                pattern=args["pattern"],
                count=args.get("count", 5),
            ))
        if tool_name == "list":
            return vm.list(self._ListRequest(path=args["path"]))
        if tool_name == "read":
            return vm.read(self._ReadRequest(path=args["path"]))
        if tool_name == "write":
            vm.write(self._WriteRequest(path=args["path"], content=args["content"]))
            return None
        if tool_name == "delete":
            vm.delete(self._DeleteRequest(path=args["path"]))
            return None

        raise ValueError(f"Unknown tool: {tool_name}")

    @staticmethod
    def _summarize(tool_name: str, response: dict[str, Any]) -> str:
        if tool_name == "outline":
            n_files = len(response.get("files", []))
            n_folders = len(response.get("folders", []))
            return f"Outline at {response.get('path', '/')}: {n_files} file(s), {n_folders} folder(s)"
        if tool_name == "search":
            snippets = response.get("snippets", [])
            return f"Search returned {len(snippets)} snippet(s)"
        if tool_name == "list":
            return f"Listed {len(response.get('files', []))} file(s), {len(response.get('folders', []))} folder(s)"
        if tool_name == "read":
            content = response.get("content", "")
            return f"Read {response.get('path', '?')} ({len(content)} chars)"
        if tool_name == "write":
            return "Write successful"
        if tool_name == "delete":
            return "Delete successful"
        return json.dumps(response, ensure_ascii=False)[:200]

    def submit_response(self, final_response: str) -> FinalSubmission:
        if self._vm is None or self._trial_id is None:
            return FinalSubmission(accepted=False, message="No active trial")

        try:
            self._vm.answer(self._AnswerRequest(answer=final_response))
        except self._ConnectError as exc:
            logger.warning("Answer submission failed: %s %s", exc.code, exc.message)

        try:
            result = self.harness.end_trial(self._EndTrialRequest(trial_id=self._trial_id))
            score = result.score if result.HasField("score") else None
            detail = list(result.score_detail)
            return FinalSubmission(
                accepted=True,
                score=score,
                message="\n".join(detail) if detail else f"trial_state={result.state}",
                raw={
                    "trial_id": result.trial_id,
                    "state": result.state,
                    "score": score,
                    "score_detail": detail,
                },
            )
        except self._ConnectError as exc:
            logger.error("end_trial failed: %s %s", exc.code, exc.message)
            return FinalSubmission(
                accepted=False,
                message=f"end_trial error: {exc.code}: {exc.message}",
            )
