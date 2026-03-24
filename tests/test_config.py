import os

from bitgn_agent.config import Settings, get_settings


def test_defaults() -> None:
    s = Settings()
    assert s.openrouter_api_key == os.environ.get("OPENROUTER_API_KEY", "")
    assert s.llm_temperature == 0.0
    assert s.max_steps == 12


def test_qdrant_is_external_false_by_default() -> None:
    s = Settings(qdrant_url="")
    assert s.qdrant_is_external is False


def test_qdrant_is_external_true_when_url_set() -> None:
    s = Settings(qdrant_url="http://qdrant:6333")
    assert s.qdrant_is_external is True


def test_explicit_overrides() -> None:
    s = Settings(
        openrouter_api_key="test-key",
        llm_model="test/model",
        qdrant_url="http://localhost:6333",
        workspace_path="/tmp/ws",
    )
    assert s.openrouter_api_key == "test-key"
    assert s.llm_model == "test/model"
    assert s.qdrant_url == "http://localhost:6333"
    assert s.workspace_path == "/tmp/ws"


def test_get_settings_returns_settings() -> None:
    s = get_settings()
    assert isinstance(s, Settings)
