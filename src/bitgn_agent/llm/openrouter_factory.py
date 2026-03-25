from __future__ import annotations

import os


def build_openrouter_chat_model(model: str = "openai/gpt-oss-120b", temperature: float = 0.0):
    """Ленивая фабрика для реальной интеграции.

    Не используется в тестах. Требует optional dependency `langchain-openai`.
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise ImportError(
            "Install optional dependency: pip install -e .[openrouter]"
        ) from e

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
