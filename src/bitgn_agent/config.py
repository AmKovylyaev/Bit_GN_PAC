from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    # --- OpenRouter / LLM ---
    openrouter_api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY", ""),
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "openai/gpt-oss-120b:free"),
    )
    llm_temperature: float = 0.0

    # --- Qdrant ---
    qdrant_url: str = field(
        default_factory=lambda: os.environ.get("QDRANT_URL", ""),
    )
    qdrant_api_key: str = field(
        default_factory=lambda: os.environ.get("QDRANT_API_KEY", ""),
    )

    # --- Workspace ---
    workspace_path: str = field(
        default_factory=lambda: os.environ.get(
            "WORKSPACE_PATH",
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "testing_workspace"),
        ),
    )

    # --- Agent ---
    max_steps: int = 12

    @property
    def qdrant_is_external(self) -> bool:
        return bool(self.qdrant_url)


def get_settings() -> Settings:
    return Settings()
