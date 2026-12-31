"""Deterministic, dependency-free hashing embeddings and lexical tokens.

This is a reproducible offline baseline, not a substitute for a medical-domain
embedding model. The retrieval interface is deliberately isolated so that a
stronger embedding provider can replace this module later.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from typing import Protocol, Sequence

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_TOKEN_WEIGHTS = {"u": 0.35, "b": 1.0, "t": 0.8, "w": 1.0}


def tokenize_counts(text: str) -> Counter:
    """Return typed token counts: u=unigram, b=bigram, t=trigram, w=word."""

    normalized = unicodedata.normalize("NFKC", text or "").lower()
    counts: Counter = Counter()
    for run in _CJK_RUN_RE.findall(normalized):
        for char in run:
            counts[f"u:{char}"] += 1
        for size, prefix in ((2, "b"), (3, "t")):
            for index in range(0, max(0, len(run) - size + 1)):
                counts[f"{prefix}:{run[index:index + size]}"] += 1
    for word in _ALNUM_RE.findall(normalized):
        counts[f"w:{word}"] += 1
    return counts


def lexical_tokens(text: str) -> list[str]:
    return list(tokenize_counts(text).keys())


def _hash_slot(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
    slot = int.from_bytes(digest[:8], "little") % dim
    sign = 1.0 if digest[8] & 1 else -1.0
    return slot, sign


def embed_text(text: str, dim: int = 384) -> list[float]:
    if dim <= 0:
        raise ValueError("embedding dim must be positive")
    counts = tokenize_counts(text)
    vector = [0.0] * dim
    for token, count in counts.items():
        slot, sign = _hash_slot(token, dim)
        weight = _TOKEN_WEIGHTS.get(token[:1], 1.0)
        vector[slot] += sign * weight * (1.0 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class EmbeddingProvider(Protocol):
    kind: str
    model: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class HashingEmbeddingProvider:
    """Offline baseline implementing the same interface as external providers."""

    kind = "hashing"

    def __init__(self, dimension: int = 384):
        if dimension <= 0:
            raise ValueError("embedding dim must be positive")
        self.dimension = int(dimension)
        self.model = f"local-hashing-{self.dimension}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [embed_text(text, self.dimension) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return embed_text(text, self.dimension)


class BM25Index:
    """Small in-memory BM25Okapi index over chunk token lists."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self.doc_tfs = [Counter(tokens) for tokens in documents]
        self.doc_lengths = [len(tokens) for tokens in documents]
        self.avg_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )
        self.doc_freq: Counter = Counter()
        for tokens in self.doc_tfs:
            for token in tokens:
                self.doc_freq[token] += 1

    def idf(self, token: str) -> float:
        df = self.doc_freq.get(token, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str], index: int) -> float:
        if not query_tokens or index < 0 or index >= self.doc_count:
            return 0.0
        tf_map = self.doc_tfs[index]
        length = self.doc_lengths[index]
        norm = self.k1 * (1.0 - self.b + self.b * (length / self.avg_length if self.avg_length else 1.0))
        total = 0.0
        for token in set(query_tokens):
            tf = tf_map.get(token, 0)
            if tf == 0:
                continue
            total += self.idf(token) * (tf * (self.k1 + 1.0)) / (tf + norm)
        return total

    def scores(self, query_tokens: list[str]) -> list[float]:
        return [self.score(query_tokens, index) for index in range(self.doc_count)]
