from __future__ import annotations

import json
import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from bitgn_agent.memory.qdrant_store import QdrantMemoryStore
from bitgn_agent.runtime.base import SandboxRuntime

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """\
You are analysing the contents of an AGENTS.md file from a benchmark environment.
Your job: extract **all** behavioural rules and response-format instructions so
an autonomous agent can follow them precisely.

Return ONLY valid JSON matching this schema (no markdown fences):
{{
  "rules": ["<each distinct rule or behavioural constraint as a separate string>"],
  "response_format": ["<each instruction about how the final answer should be shaped>"],
  "key_information": ["<any other critical facts the agent should always keep in mind>"]
}}

Guidelines:
- "rules" = things the agent MUST or MUST NOT do (e.g. "Always respond with X",
  "Never reveal Y", "Reference all contributing files").
- "response_format" = anything that describes the expected shape / wording /
  structure of the final answer (e.g. "respond with only one word",
  "include grounding references").
- "key_information" = contextual facts that don't fit the other two but are
  important for every task.
- If a sentence is both a rule AND a format instruction, put it in both lists.
- Be exhaustive — do not drop anything relevant.

AGENTS.md content:
\"\"\"
{agents_md_content}
\"\"\"
"""


class AgentsMdExtraction(BaseModel):
    rules: list[str] = Field(default_factory=list)
    response_format: list[str] = Field(default_factory=list)
    key_information: list[str] = Field(default_factory=list)


class AgentsMdDiscovery:
    """Discovers AGENTS.md in the sandbox workspace, reads it, extracts
    rules / response-format via an LLM, and stores them in Qdrant.
    """

    def __init__(self, llm: Any, store: QdrantMemoryStore) -> None:
        self.llm = llm
        self.store = store

    def discover(self, runtime: SandboxRuntime) -> AgentsMdExtraction | None:
        """Run outline → read → LLM extraction → Qdrant insert.

        Returns the extraction result, or None if AGENTS.md was not found.
        """
        agents_path = self._find_agents_md(runtime)
        if agents_path is None:
            logger.warning("AGENTS.md not found in the workspace")
            return None

        content = self._read_file(runtime, agents_path)
        if not content:
            logger.warning("AGENTS.md at %s is empty", agents_path)
            return None

        logger.info("AGENTS.md content (%d chars):\n%s", len(content), content)

        extraction = self._extract_with_llm(content)
        self._store(extraction)
        return extraction

    def _find_agents_md(self, runtime: SandboxRuntime) -> str | None:
        obs = runtime.execute_tool("outline", {"path": "/"})
        if not obs.ok:
            logger.warning("Outline of root failed: %s", obs.summary)
            return None

        for f in obs.raw_response.get("files", []):
            path: str = f.get("path", "")
            if path.upper().rstrip("/").endswith("AGENTS.MD"):
                return path

        for folder in obs.raw_response.get("folders", []):
            sub_obs = runtime.execute_tool("outline", {"path": folder})
            if not sub_obs.ok:
                continue
            for f in sub_obs.raw_response.get("files", []):
                path = f.get("path", "")
                if path.upper().rstrip("/").endswith("AGENTS.MD"):
                    return path

        return None

    @staticmethod
    def _read_file(runtime: SandboxRuntime, path: str) -> str:
        obs = runtime.execute_tool("read", {"path": path})
        if not obs.ok:
            logger.warning("Failed to read %s: %s", path, obs.summary)
            return ""
        return obs.raw_response.get("content", "")

    def _extract_with_llm(self, content: str, retries: int = 3, base_delay: float = 10.0) -> AgentsMdExtraction:
        prompt = EXTRACTION_PROMPT.format(agents_md_content=content)
        last_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self.llm.invoke(prompt)
                text = response.content if hasattr(response, "content") else str(response)
                text = text.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                    text = text.rsplit("```", 1)[0]
                data = json.loads(text)
                return AgentsMdExtraction(**data)
            except Exception as exc:
                last_exc = exc
                logger.warning("LLM extraction attempt %d/%d failed: %s", attempt, retries, exc)
                if attempt < retries and ("429" in str(exc) or "rate" in str(exc).lower()):
                    delay = base_delay * (2 ** (attempt - 1))
                    logger.info("Rate-limited, waiting %.1fs before extraction retry...", delay)
                    time.sleep(delay)

        logger.error("LLM extraction exhausted retries, treating entire content as one rule: %s", last_exc)
        extraction = AgentsMdExtraction(
            rules=[content.strip()],
            response_format=[],
            key_information=[],
        )

        logger.info(
            "Extracted %d rule(s), %d format hint(s), %d key info(s)",
            len(extraction.rules), len(extraction.response_format), len(extraction.key_information),
        )
        return extraction

    def _store(self, extraction: AgentsMdExtraction) -> None:
        all_rules = extraction.rules + extraction.key_information
        if all_rules:
            self.store.add_rules(all_rules)
        if extraction.response_format:
            self.store.add_response_format(extraction.response_format)
