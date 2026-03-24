from __future__ import annotations

import logging
import os
from typing import Callable

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
EMBED_DIM = 2048


def build_openrouter_chat_model(model: str = "openai/gpt-oss-120b:free", temperature: float = 0.0):
    """Lazy factory for a LangChain ChatModel routed through OpenRouter."""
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
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        max_retries=2,
        request_timeout=120,
        default_headers={
            "HTTP-Referer": "https://github.com/bitgn-agent",
            "X-Title": "bitgn-agent",
        },
    )


def build_openrouter_embedder(
    model: str = EMBED_MODEL,
) -> Callable[[list[str]], list[list[float]]]:
    """Return a callable that embeds a batch of texts via OpenRouter.

    Uses the free NVIDIA Llama Nemotron Embed VL 1B V2 model (2048-dim).
    Requires ``OPENROUTER_API_KEY`` in the environment.
    """
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError(
            "Install openai: pip install openai"
        ) from e

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/bitgn-agent",
            "X-Title": "bitgn-agent",
        },
    )

    def _embed(texts: list[str]) -> list[list[float]]:
        response = client.embeddings.create(model=model, input=texts)
        return [item.embedding for item in response.data]

    logger.info("OpenRouter embedder ready (model=%s, dim=%d)", model, EMBED_DIM)
    return _embed
