"""Tests for the FastAPI application.

/health is tested directly.
/ask is tested with the real ConversationManager but a deterministic
(fake) planner — no OpenRouter key required.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from bitgn_agent.config import Settings
from bitgn_agent.memory.qdrant_store import QdrantMemoryStore

import bitgn_agent.api as api_module
from bitgn_agent.api import app


@pytest.fixture(autouse=True)
def _inject_store_and_settings(tmp_path: Path) -> None:
    """Populate the module-level globals that the lifespan would set."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "AGENTS.MD").write_text("# Rules\nBe helpful.\n")
    (workspace / "projects").mkdir()
    (workspace / "projects" / "atlas.md").write_text(
        "# Project Atlas\n\n- owner_employee_id: e_101\n"
    )
    (workspace / "employees").mkdir()
    (workspace / "employees" / "e_101.md").write_text(
        "# Alice Brown\n\n- email: alice.brown@company.test\n"
    )

    store = QdrantMemoryStore()
    store.ensure_collections()

    settings = Settings(
        openrouter_api_key="",
        workspace_path=str(workspace),
    )

    api_module._store = store
    api_module._settings = settings

    yield

    api_module._store = None
    api_module._settings = None


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app, raise_server_exceptions=True)




def test_health_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["qdrant_connected"] is True
    assert body["workspace"] != ""



def test_ask_with_fake_planner(client: TestClient) -> None:
    """Patch LLMPlanner and LocalFilesystemRuntime inside the api module
    so the /ask endpoint uses deterministic fakes — no API key needed."""
    from bitgn_agent.planning.fake_planner import DeterministicFakePlanner
    from bitgn_agent.runtime.fake_sandbox import FakeMiniSandbox

    with (
        patch.object(api_module, "LLMPlanner", return_value=DeterministicFakePlanner()),
        patch.object(api_module, "LocalFilesystemRuntime", return_value=FakeMiniSandbox()),
    ):
        resp = client.post("/ask", json={
            "question": "Find the email of project Atlas owner",
            "max_steps": 12,
        })

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] is not None
    assert "alice.brown@company.test" in body["answer"]
    assert body["steps"] >= 3
    assert len(body["history"]) >= 2



def test_ask_rejects_empty_question(client: TestClient) -> None:
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ask_rejects_too_many_steps(client: TestClient) -> None:
    resp = client.post("/ask", json={"question": "hi", "max_steps": 100})
    assert resp.status_code == 422
