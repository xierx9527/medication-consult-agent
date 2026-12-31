"""Load structured labels, chunk them, and run hybrid vector + BM25 retrieval."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunking import Chunk, DEFAULT_MAX_CHARS, chunk_label
from .config import Settings
from .embeddings import (
    BM25Index,
    EmbeddingProvider,
    HashingEmbeddingProvider,
    cosine_similarity,
    lexical_tokens,
)
from .label_extract import label_holder
from .model_clients import ModelClientError, build_embedding_provider
from .vectorstore import QdrantError, QdrantVectorStore

logger = logging.getLogger(__name__)


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0
    lexical_rank: int = 0
    vector_rank: int = 0


class KnowledgeBase:
    """In-memory retrieval index built from data/labels/*.json."""

    def __init__(
        self,
        settings: Settings,
        labels: dict[str, dict] | None = None,
        qdrant_store: QdrantVectorStore | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings
        self.labels: dict[str, dict] = labels if labels is not None else self._load_labels()
        if not self.labels:
            raise RuntimeError(
                f"No label JSON files found in {settings.labels_dir}. "
                "Run `python scripts/build_labels.py` first."
            )
        self.catalog = load_json(settings.curated_dir / "drug_catalog.json", {"drugs": []})
        self.catalog_aliases: dict[str, list] = {}
        for raw in self.catalog.get("drugs", []) or []:
            if isinstance(raw, dict) and raw.get("drug_id"):
                self.catalog_aliases[raw["drug_id"]] = list(raw.get("aliases", []) or [])
        self.manifest = load_json(settings.labels_dir / "_manifest.json", {})

        self.chunks: list[Chunk] = []
        for drug_id in sorted(self.labels):
            self.chunks.extend(chunk_label(self.labels[drug_id], max_chars=max_chars))
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.chunk_order = {chunk.chunk_id: index for index, chunk in enumerate(self.chunks)}
        self._chunk_index = {chunk.chunk_id: index for index, chunk in enumerate(self.chunks)}
        if len(self.chunk_by_id) != len(self.chunks):
            raise RuntimeError("Duplicate chunk ids generated; check label drug_id values.")

        self.tokenized = [lexical_tokens(chunk.text) for chunk in self.chunks]
        self.bm25 = BM25Index(self.tokenized)
        provider = embedding_provider or build_embedding_provider(settings)
        self.embedding_error = ""
        try:
            vectors = provider.embed_documents([chunk.text for chunk in self.chunks])
        except ModelClientError as exc:
            if provider.kind == "hashing":
                raise
            self.embedding_error = (
                f"Embedding request failed ({exc}); using local hashing fallback."
            )
            logger.warning(self.embedding_error)
            provider = HashingEmbeddingProvider(settings.embedding_dim)
            vectors = provider.embed_documents([chunk.text for chunk in self.chunks])
        if len(vectors) != len(self.chunks):
            raise RuntimeError("Embedding provider returned the wrong number of vectors.")
        inferred_dim = len(vectors[0]) if vectors else settings.embedding_dim
        if inferred_dim <= 0 or any(len(vector) != inferred_dim for vector in vectors):
            raise RuntimeError("Embedding provider returned inconsistent vector dimensions.")
        if provider.dimension not in (0, inferred_dim):
            raise RuntimeError("Embedding provider dimension metadata was inconsistent.")
        self.embedding_provider = provider
        self.vectors = vectors
        self.dim = inferred_dim
        self.qdrant = qdrant_store
        self.local_vector_backend = (
            "local-hashing" if provider.kind == "hashing" else "local-external"
        )
        self.vector_backend = self.local_vector_backend
        self.qdrant_error = ""
        if settings.qdrant_url:
            self._init_qdrant(qdrant_store)

    def _load_labels(self) -> dict[str, dict]:
        labels: dict[str, dict] = {}
        for path in sorted(self.settings.labels_dir.glob("*.json")):
            if path.name.startswith("_"):
                continue
            payload = load_json(path, None)
            if isinstance(payload, dict) and payload.get("drug_id"):
                labels[payload["drug_id"]] = payload
        return labels

    def _init_qdrant(self, qdrant_store: QdrantVectorStore | None) -> None:
        store = qdrant_store or QdrantVectorStore(
            self.settings.qdrant_url,
            self.settings.qdrant_collection,
            self.dim,
            timeout=self.settings.qdrant_timeout,
            startup_wait=self.settings.qdrant_startup_wait,
        )
        if store.dim != self.dim:
            self.qdrant_error = (
                f"Qdrant dimension {store.dim} does not match embedding dimension "
                f"{self.dim}; using local index."
            )
            logger.warning(self.qdrant_error)
            return
        if not store.wait_until_ready():
            self.qdrant_error = "Qdrant was not ready before the startup timeout; using local index."
            logger.warning(self.qdrant_error)
            return
        try:
            points = [
                {
                    "id": store.point_id(chunk.chunk_id),
                    "vector": vector,
                    "payload": {
                        "chunk_id": chunk.chunk_id,
                        "drug_id": chunk.drug_id,
                        "section": chunk.section,
                        "section_label": chunk.section_label,
                    },
                }
                for chunk, vector in zip(self.chunks, self.vectors)
            ]
            store.recreate(points)
            self.qdrant = store
            self.vector_backend = "qdrant"
        except QdrantError as exc:
            self.qdrant_error = f"{exc}; using local index."
            logger.warning(self.qdrant_error)

    def __len__(self) -> int:
        return len(self.chunks)

    def get_label(self, drug_id: str) -> dict | None:
        return self.labels.get(drug_id)

    def section_chunks(self, drug_id: str, sections: list[str] | None = None) -> list[Chunk]:
        result = [chunk for chunk in self.chunks if chunk.drug_id == drug_id]
        if sections:
            wanted = set(sections)
            result = [chunk for chunk in result if chunk.section in wanted]
        return result

    def _candidate_indexes(
        self, drug_ids: list[str] | None, sections: list[str] | None
    ) -> list[int]:
        result: list[int] = []
        wanted_drugs = set(drug_ids) if drug_ids else None
        wanted_sections = set(sections) if sections else None
        for index, chunk in enumerate(self.chunks):
            if wanted_drugs is not None and chunk.drug_id not in wanted_drugs:
                continue
            if wanted_sections is not None and chunk.section not in wanted_sections:
                continue
            result.append(index)
        return result

    def search(
        self,
        query: str,
        top_k: int = 6,
        drug_ids: list[str] | None = None,
        sections: list[str] | None = None,
        mode: str = "hybrid",
    ) -> list[SearchResult]:
        """Hybrid retrieval over a filtered candidate set.

        mode: hybrid (weighted reciprocal rank fusion), lexical, or vector.
        """

        if top_k <= 0 or not (query or "").strip():
            return []
        candidate_indexes = self._candidate_indexes(drug_ids, sections)
        if not candidate_indexes:
            return []
        query_tokens = lexical_tokens(query)
        if not query_tokens:
            return []

        lexical_all = self.bm25.scores(query_tokens)
        lex_ranked = sorted(
            candidate_indexes,
            key=lambda idx: (-lexical_all[idx], self.chunk_order[self.chunks[idx].chunk_id]),
        )
        lex_rank = {idx: rank + 1 for rank, idx in enumerate(lex_ranked)}
        vector_scores: dict[int, float] = {}
        dense_ranked: list[int] = []
        query_vector: list[float] | None = None
        if mode in ("hybrid", "vector"):
            try:
                query_vector = self.embedding_provider.embed_query(query)
            except ModelClientError as exc:
                logger.warning(
                    "Embedding query failed; falling back to lexical retrieval: %s", exc
                )
                if mode == "vector":
                    return []
                query_vector = None
            if query_vector is not None:
                if self.qdrant is not None and self.vector_backend == "qdrant":
                    try:
                        hits = self.qdrant.search(
                            query_vector,
                            limit=len(candidate_indexes),
                            drug_ids=drug_ids,
                            sections=sections,
                        )
                        for chunk_id, score in hits:
                            index = self._chunk_index.get(chunk_id)
                            if index is not None and index in set(candidate_indexes):
                                vector_scores[index] = score
                    except QdrantError as exc:
                        logger.warning(
                            "Qdrant search failed, falling back to in-memory vectors: %s",
                            exc,
                        )
                        self.qdrant_error = str(exc)
                        self.vector_backend = self.local_vector_backend
                        self.qdrant = None
                if not vector_scores:
                    for index in candidate_indexes:
                        vector_scores[index] = cosine_similarity(
                            query_vector, self.vectors[index]
                        )
                dense_ranked = sorted(
                    candidate_indexes,
                    key=lambda idx: (
                        -vector_scores.get(idx, 0.0),
                        self.chunk_order[self.chunks[idx].chunk_id],
                    )
                )
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_ranked)}

        results: list[SearchResult] = []
        for index in candidate_indexes:
            lex_score = lexical_all[index]
            vec_score = vector_scores.get(index, 0.0)
            if mode == "lexical":
                fused = lex_score
            elif mode == "vector":
                fused = vec_score
            elif query_vector is None:
                fused = lex_score
            else:
                fused = 0.58 / (60 + lex_rank[index]) + 0.42 / (60 + dense_rank.get(index, len(candidate_indexes) + 1))
            results.append(
                SearchResult(
                    chunk=self.chunks[index],
                    score=fused,
                    lexical_score=lex_score,
                    vector_score=vec_score,
                    lexical_rank=lex_rank[index],
                    vector_rank=dense_rank.get(index, 0),
                )
            )
        results.sort(key=lambda item: (-item.score, self.chunk_order[item.chunk.chunk_id]))
        return results[:top_k]

    def citation(self, chunk_id: str, citation_id: str = "") -> dict:
        chunk = self.chunk_by_id[chunk_id]
        label = self.labels[chunk.drug_id]
        version = label.get("version") or {}
        source = label.get("source") or {}
        citation = {
            "id": citation_id,
            "chunk_id": chunk.chunk_id,
            "drug_id": chunk.drug_id,
            "generic_name": label.get("generic_name", ""),
            "trade_name": label.get("trade_name", ""),
            "specification": label.get("specification", ""),
            "manufacturer": label_holder(label),
            "marketing_authorization_holder": label.get("marketing_authorization_holder", ""),
            "approval_number": label.get("approval_number", ""),
            "version_date": version.get("effective_version_date", ""),
            "section": chunk.section,
            "section_label": chunk.section_label,
            "quote": chunk.text,
            "source_name": source.get("name", ""),
            "source_type": source.get("type", ""),
            "source_url": source.get("page_url") or source.get("url", ""),
            "raw_snapshot": source.get("raw_snapshot", ""),
            "retrieved_at": source.get("retrieved_at", ""),
        }
        return citation

    def find_evidence_chunk(
        self, drug_id: str, section: str, quote: str = "", preferred_index: int | None = None
    ) -> Chunk | None:
        chunks = self.section_chunks(drug_id, [section] if section else None)
        if not chunks:
            chunks = [chunk for chunk in self.chunks if chunk.drug_id == drug_id]
        if not chunks:
            return None
        if preferred_index is not None:
            for chunk in chunks:
                if chunk.index == preferred_index:
                    return chunk
        if quote:
            needle = "".join(quote.split())
            for chunk in chunks:
                if needle and needle in "".join(chunk.text.split()):
                    return chunk
        return chunks[0]

    def label_summary(self, label: dict) -> dict:
        version = label.get("version") or {}
        source = label.get("source") or {}
        aliases = list(label.get("aliases", []) or [])
        seen = {
            (
                alias.get("text") if isinstance(alias, dict) else alias,
                alias.get("type", "ingredient") if isinstance(alias, dict) else "ingredient",
            )
            for alias in aliases
        }
        for alias in self.catalog_aliases.get(label["drug_id"], []):
            key = (
                alias.get("text") if isinstance(alias, dict) else alias,
                alias.get("type", "ingredient") if isinstance(alias, dict) else "ingredient",
            )
            if key not in seen:
                aliases.append(alias)
                seen.add(key)
        return {
            "drug_id": label["drug_id"],
            "generic_name": label.get("generic_name", ""),
            "trade_name": label.get("trade_name", ""),
            "ingredient": label.get("ingredient", ""),
            "specification": label.get("specification", ""),
            "manufacturer": label_holder(label),
            "marketing_authorization_holder": label.get("marketing_authorization_holder", ""),
            "approval_number": label.get("approval_number", ""),
            "version_date": version.get("effective_version_date", ""),
            "approved_date": version.get("approved_date", ""),
            "risk_tags": label.get("risk_tags", []),
            "aliases": aliases,
            "source_name": source.get("name", ""),
            "source_type": source.get("type", ""),
            "source_url": source.get("page_url") or source.get("url", ""),
            "retrieved_at": source.get("retrieved_at", ""),
            "verification_status": (label.get("verification") or {}).get("status", ""),
            "chunk_count": len(self.section_chunks(label["drug_id"])),
            "has_special_populations": bool(label.get("special_populations")),
        }

    def stats(self) -> dict:
        section_counts = Counter(chunk.section for chunk in self.chunks)
        risk_counts = Counter(
            tag for label in self.labels.values() for tag in label.get("risk_tags", [])
        )
        source_counts = Counter(
            (label.get("source") or {}).get("type", "unknown")
            for label in self.labels.values()
        )
        if self.embedding_provider.kind == "hashing":
            embedding_label = "local hashing (char n-gram + word tokens)"
        else:
            embedding_label = f"OpenAI-compatible embedding ({self.embedding_provider.model})"
        if self.vector_backend == "qdrant":
            embedding_label += " stored in Qdrant"
        return {
            "label_count": len(self.labels),
            "chunk_count": len(self.chunks),
            "section_counts": dict(section_counts),
            "risk_tag_counts": dict(risk_counts),
            "source_type_counts": dict(source_counts),
            "vector_backend": self.vector_backend,
            "embedding": embedding_label,
            "embedding_provider": self.embedding_provider.kind,
            "embedding_model": self.embedding_provider.model,
            "embedding_dim": self.dim,
            "embedding_error": self.embedding_error,
            "local_vector_backend": self.local_vector_backend,
            "qdrant_enabled": bool(self.settings.qdrant_url),
            "qdrant_error": self.qdrant_error,
            "labels_built_at": self.manifest.get("generated_at", ""),
            "app_version": self.settings.app_version,
            "source_counts": dict(source_counts),
        }
