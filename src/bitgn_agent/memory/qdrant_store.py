from __future__ import annotations

import hashlib
import logging
from typing import Callable
from uuid import uuid4

from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

RULES_COLLECTION = "rules"
RESPONSE_FORMAT_COLLECTION = "response_format"

HASH_VECTOR_SIZE = 64


def _hash_vector(text: str, size: int = HASH_VECTOR_SIZE) -> list[float]:
    """Deterministic hash-based vector — used when no real embedder is provided."""
    result: list[float] = []
    for i in range(0, size, 8):
        digest = hashlib.sha256(f"{i}:{text}".encode()).digest()
        for b in digest[:min(8, size - i)]:
            result.append(b / 255.0)
    return result[:size]


EmbedFn = Callable[[list[str]], list[list[float]]]


class QdrantMemoryStore:
    """In-memory Qdrant store with two collections.

    * ``rules``           – behavioural rules / constraints extracted from AGENTS.md
    * ``response_format`` – instructions on how the final answer should be shaped

    If *embed_fn* is provided it is used to produce real semantic vectors
    (e.g. from OpenRouter Nemotron Embed).  Otherwise a deterministic hash
    vector is used — fine for the primary scroll-all access pattern, but
    not meaningful for nearest-neighbour search.
    """

    def __init__(self, embed_fn: EmbedFn | None = None) -> None:
        self.client = QdrantClient(":memory:")
        self._embed_fn = embed_fn
        self._vector_size: int | None = None
        self._rules_populated = False
        self._format_populated = False

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._embed_fn is not None:
            vectors = self._embed_fn(texts)
            if self._vector_size is None and vectors:
                self._vector_size = len(vectors[0])
                logger.info("Detected embedding dimension: %d", self._vector_size)
            return vectors
        return [_hash_vector(t) for t in texts]

    def _get_vector_size(self) -> int:
        if self._vector_size is not None:
            return self._vector_size
        if self._embed_fn is not None:
            probe = self._embed_fn(["probe"])
            self._vector_size = len(probe[0])
            return self._vector_size
        return HASH_VECTOR_SIZE

    def _ensure_collection(self, name: str) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if name not in collections:
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=self._get_vector_size(),
                    distance=models.Distance.COSINE,
                ),
            )

    def _upsert_documents(self, collection: str, documents: list[str]) -> None:
        self._ensure_collection(collection)
        vectors = self._embed(documents)
        points = [
            models.PointStruct(
                id=uuid4().hex,
                vector=vec,
                payload={"document": doc},
            )
            for doc, vec in zip(documents, vectors)
        ]
        self.client.upsert(collection_name=collection, points=points)

    def add_rules(self, rules: list[str]) -> None:
        if not rules:
            return
        self._upsert_documents(RULES_COLLECTION, rules)
        self._rules_populated = True
        logger.info("Stored %d rule(s) in Qdrant collection '%s'", len(rules), RULES_COLLECTION)

    def add_response_format(self, formats: list[str]) -> None:
        if not formats:
            return
        self._upsert_documents(RESPONSE_FORMAT_COLLECTION, formats)
        self._format_populated = True
        logger.info(
            "Stored %d format hint(s) in Qdrant collection '%s'",
            len(formats), RESPONSE_FORMAT_COLLECTION,
        )

    def _scroll_all(self, collection: str) -> list[str]:
        records, _ = self.client.scroll(
            collection_name=collection, limit=500, with_payload=True,
        )
        return [r.payload["document"] for r in records if "document" in (r.payload or {})]

    def get_all_rules(self) -> list[str]:
        if not self._rules_populated:
            return []
        return self._scroll_all(RULES_COLLECTION)

    def get_all_response_format(self) -> list[str]:
        if not self._format_populated:
            return []
        return self._scroll_all(RESPONSE_FORMAT_COLLECTION)

    def query_rules(self, query: str, top_k: int = 5) -> list[str]:
        if not self._rules_populated:
            return []
        query_vec = self._embed([query])[0]
        hits = self.client.query_points(
            collection_name=RULES_COLLECTION,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        )
        return [h.payload["document"] for h in hits.points if "document" in (h.payload or {})]

    def query_response_format(self, query: str, top_k: int = 5) -> list[str]:
        if not self._format_populated:
            return []
        query_vec = self._embed([query])[0]
        hits = self.client.query_points(
            collection_name=RESPONSE_FORMAT_COLLECTION,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        )
        return [h.payload["document"] for h in hits.points if "document" in (h.payload or {})]

    @property
    def is_populated(self) -> bool:
        return self._rules_populated or self._format_populated
