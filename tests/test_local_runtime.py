from pathlib import Path

import pytest

from bitgn_agent.runtime.local import LocalFilesystemRuntime


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "AGENTS.MD").write_text("# Rules\nBe helpful.\n")
    (tmp_path / "projects").mkdir()
    (tmp_path / "projects" / "atlas.md").write_text(
        "# Project Atlas\n\n- owner_employee_id: e_101\n"
    )
    (tmp_path / "employees").mkdir()
    (tmp_path / "employees" / "e_101.md").write_text(
        "# Alice Brown\n\n- email: alice.brown@company.test\n"
    )
    return tmp_path


@pytest.fixture()
def runtime(workspace: Path) -> LocalFilesystemRuntime:
    return LocalFilesystemRuntime(workspace_root=workspace, task_prompt="test task")



def test_start_episode(runtime: LocalFilesystemRuntime) -> None:
    ep = runtime.start_episode()
    assert ep.task_prompt == "test task"
    assert ep.session_id.startswith("sess_")
    assert ep.environment_snapshot["runtime"] == "local_filesystem"


def test_list_tools_returns_six(runtime: LocalFilesystemRuntime) -> None:
    tools = runtime.list_tools()
    names = {t["name"] for t in tools}
    assert names == {"outline", "search", "list", "read", "write", "delete"}


def test_submit_response_always_accepted(runtime: LocalFilesystemRuntime) -> None:
    sub = runtime.submit_response("hello")
    assert sub.accepted is True


def test_outline_root(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("outline", {"path": "/"})
    assert obs.ok is True
    file_paths = [f["path"] for f in obs.raw_response["files"]]
    folder_names = obs.raw_response["folders"]
    assert "AGENTS.MD" in file_paths
    assert "projects" in folder_names
    assert "employees" in folder_names


def test_outline_subfolder(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("outline", {"path": "/projects"})
    assert obs.ok is True
    files = obs.raw_response["files"]
    assert any("atlas.md" in f["path"] for f in files)


def test_outline_single_file(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("outline", {"path": "/AGENTS.MD"})
    assert obs.ok is True
    assert len(obs.raw_response["files"]) == 1
    assert obs.raw_response["files"][0]["headers"] == ["Rules"]


def test_outline_extracts_headers(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("outline", {"path": "/projects"})
    atlas = next(f for f in obs.raw_response["files"] if "atlas" in f["path"])
    assert "Project Atlas" in atlas["headers"]


def test_outline_missing_path(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("outline", {"path": "/nonexistent"})
    assert obs.ok is False
    assert obs.error == "not_found"


def test_list_root(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("list", {"path": "/"})
    assert obs.ok is True
    assert "AGENTS.MD" in obs.raw_response["files"]
    assert "projects" in obs.raw_response["folders"]


def test_list_not_a_directory(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("list", {"path": "/AGENTS.MD"})
    assert obs.ok is False
    assert obs.error == "not_found"


def test_read_file(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("read", {"path": "/AGENTS.MD"})
    assert obs.ok is True
    assert "Be helpful" in obs.raw_response["content"]


def test_read_missing_file(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("read", {"path": "/no_such_file.txt"})
    assert obs.ok is False
    assert obs.error == "not_found"



def test_write_creates_file(runtime: LocalFilesystemRuntime, workspace: Path) -> None:
    obs = runtime.execute_tool("write", {"path": "/new.txt", "content": "hello"})
    assert obs.ok is True
    assert (workspace / "new.txt").read_text() == "hello"


def test_write_creates_subdirectories(runtime: LocalFilesystemRuntime, workspace: Path) -> None:
    obs = runtime.execute_tool("write", {"path": "/a/b/c.txt", "content": "deep"})
    assert obs.ok is True
    assert (workspace / "a" / "b" / "c.txt").read_text() == "deep"


def test_delete_file(runtime: LocalFilesystemRuntime, workspace: Path) -> None:
    obs = runtime.execute_tool("delete", {"path": "/AGENTS.MD"})
    assert obs.ok is True
    assert not (workspace / "AGENTS.MD").exists()


def test_delete_nonexistent_is_ok(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("delete", {"path": "/ghost.txt"})
    assert obs.ok is True


def test_search_finds_match(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("search", {"pattern": "alice", "count": 5})
    assert obs.ok is True
    snippets = obs.raw_response["snippets"]
    assert len(snippets) >= 1
    assert any("alice" in s["match"].lower() for s in snippets)


def test_search_no_match(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("search", {"pattern": "zzz_no_match_zzz"})
    assert obs.ok is True
    assert obs.raw_response["snippets"] == []


def test_search_invalid_regex(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("search", {"pattern": "[invalid"})
    assert obs.ok is False
    assert obs.error == "invalid_regex"


def test_unknown_tool(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("nope", {})
    assert obs.ok is False
    assert obs.error == "unknown_tool"


def test_path_escape_blocked(runtime: LocalFilesystemRuntime) -> None:
    obs = runtime.execute_tool("read", {"path": "/../../../etc/passwd"})
    assert obs.ok is False
    assert obs.error == "permission_denied"
