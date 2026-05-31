"""Small local TF-IDF store for lexical retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .store import SearchResult
from .types import DocumentChunk


TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+-]{1,}")
STOPWORDS = {
    "about",
    "after",
    "also",
    "among",
    "and",
    "are",
    "based",
    "been",
    "between",
    "both",
    "but",
    "can",
    "during",
    "each",
    "for",
    "from",
    "had",
    "has",
    "have",
    "into",
    "may",
    "more",
    "not",
    "our",
    "patients",
    "study",
    "than",
    "that",
    "the",
    "their",
    "these",
    "this",
    "using",
    "was",
    "were",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_RE.findall(text.lower())
        if token not in STOPWORDS and len(token) <= 48
    ]


def _normalize(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return vector
    return {term: value / norm for term, value in vector.items()}


def _tfidf_from_counts(
    counts: Counter[str],
    idf: dict[str, float],
    *,
    max_terms: int | None = None,
) -> dict[str, float]:
    weighted = {
        term: (1.0 + math.log(count)) * idf[term]
        for term, count in counts.items()
        if term in idf
    }
    if max_terms is not None and len(weighted) > max_terms:
        weighted = dict(
            sorted(weighted.items(), key=lambda item: item[1], reverse=True)[:max_terms]
        )
    return _normalize(weighted)


class TfidfStore:
    """Disk-backed TF-IDF index with no service or model dependency."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.chunk_path = self.index_dir / "chunks.jsonl"
        self.vector_path = self.index_dir / "tfidf_vectors.jsonl"
        self.meta_path = self.index_dir / "tfidf_meta.json"
        self._chunks: list[DocumentChunk] | None = None
        self._vectors: list[dict[str, float]] | None = None
        self._idf: dict[str, float] | None = None

    @classmethod
    def create(
        cls,
        index_dir: str | Path,
        chunks: list[DocumentChunk],
        *,
        min_df: int = 1,
        max_df_ratio: float = 0.95,
        max_terms_per_chunk: int | None = 700,
        build_config: dict[str, Any] | None = None,
    ) -> "TfidfStore":
        if not chunks:
            raise ValueError("Cannot create an empty TF-IDF store")

        tokenized = [tokenize(chunk.embedding_text()) for chunk in chunks]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(set(tokens))

        document_count = len(chunks)
        max_df = max(1, int(document_count * max_df_ratio))
        idf = {
            term: math.log((1.0 + document_count) / (1.0 + df)) + 1.0
            for term, df in document_frequency.items()
            if df >= min_df and df <= max_df
        }
        if not idf:
            raise ValueError("No TF-IDF vocabulary terms survived filtering")

        vectors = [
            _tfidf_from_counts(
                Counter(tokens),
                idf,
                max_terms=max_terms_per_chunk,
            )
            for tokens in tokenized
        ]

        store = cls(index_dir)
        store.index_dir.mkdir(parents=True, exist_ok=True)
        store.chunk_path.write_text(
            "".join(json.dumps(chunk.to_json()) + "\n" for chunk in chunks),
            encoding="utf-8",
        )
        store.vector_path.write_text(
            "".join(json.dumps(vector, sort_keys=True) + "\n" for vector in vectors),
            encoding="utf-8",
        )
        store.meta_path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "retrieval_backend": "tfidf",
                    "chunk_count": document_count,
                    "vocabulary_size": len(idf),
                    "min_df": min_df,
                    "max_df_ratio": max_df_ratio,
                    "max_terms_per_chunk": max_terms_per_chunk,
                    "idf": idf,
                    "build_config": build_config or {},
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        store._chunks = chunks
        store._vectors = vectors
        store._idf = idf
        return store

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    @property
    def idf(self) -> dict[str, float]:
        if self._idf is None:
            self._idf = {
                term: float(value)
                for term, value in self.metadata.get("idf", {}).items()
            }
        return self._idf

    @property
    def chunks(self) -> list[DocumentChunk]:
        if self._chunks is None:
            self._chunks = [
                DocumentChunk.from_json(json.loads(line))
                for line in self.chunk_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return self._chunks

    @property
    def vectors(self) -> list[dict[str, float]]:
        if self._vectors is None:
            self._vectors = [
                {term: float(value) for term, value in json.loads(line).items()}
                for line in self.vector_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return self._vectors

    def _query_vector(self, query: str) -> dict[str, float]:
        return _tfidf_from_counts(Counter(tokenize(query)), self.idf)

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_vector = self._query_vector(query)
        if not query_vector:
            return []

        scored: list[tuple[int, float]] = []
        query_terms = set(query_vector)
        for index, vector in enumerate(self.vectors):
            score = sum(
                query_vector[term] * vector.get(term, 0.0)
                for term in query_terms
            )
            if min_score is None or score >= min_score:
                scored.append((index, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            SearchResult(self.chunks[index], float(score), rank)
            for rank, (index, score) in enumerate(scored[:top_k], start=1)
        ]
