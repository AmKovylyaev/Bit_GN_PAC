#!/usr/bin/env python3
"""Daily AGENTS.md synchronisation script.

Reads AGENTS.md from the workspace, extracts rules / response-format via
LLM, clears stale Qdrant data and re-inserts.  Intended to be called by
cron once a day inside the Docker container.
"""

from __future__ import annotations

import logging
import sys

from bitgn_agent.config import get_settings
from bitgn_agent.discovery.agents_md import AgentsMdDiscovery
from bitgn_agent.llm.openrouter_factory import build_openrouter_chat_model
from bitgn_agent.memory.qdrant_store import QdrantMemoryStore
from bitgn_agent.runtime.local import LocalFilesystemRuntime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> int:
    settings = get_settings()

    if not settings.openrouter_api_key:
        logger.error("OPENROUTER_API_KEY is not set — cannot run LLM extraction")
        return 1

    embed_fn = None
    try:
        from bitgn_agent.llm.openrouter_factory import build_openrouter_embedder
        embed_fn = build_openrouter_embedder()
    except Exception as exc:
        logger.warning("Embedder unavailable, falling back to hash vectors: %s", exc)

    store = QdrantMemoryStore(
        url=settings.qdrant_url or None,
        api_key=settings.qdrant_api_key or None,
        embed_fn=embed_fn,
    )

    store.clear()

    runtime = LocalFilesystemRuntime(
        workspace_root=settings.workspace_path,
        task_prompt="(sync job — not a real task)",
    )

    llm = build_openrouter_chat_model(
        model=settings.llm_model,
        temperature=0.0,
    )

    discovery = AgentsMdDiscovery(llm=llm, store=store)
    extraction = discovery.discover(runtime)

    if extraction is None:
        logger.warning("No AGENTS.md found in %s — collections left empty", settings.workspace_path)
        return 0

    logger.info(
        "Sync complete: %d rule(s), %d format hint(s), %d key info(s)",
        len(extraction.rules),
        len(extraction.response_format),
        len(extraction.key_information),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
