"""Offline BM25 baseline and optional search over precomputed vectors.

This module uses only the Python standard library. The Chinese tokenizer is a
small reproducible character-bigram baseline, not a linguistic segmenter.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Mapping, Sequence


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Tokenize English-like text and Chinese text deterministically.

    - Latin letters/digits: lowercase alphanumeric tokens.
    - Consecutive Chinese characters: overlapping character bigrams.
    - A single Chinese character is retained as a token.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    tokens: list[str] = []
    for segment in _TOKEN_RE.findall(text.lower()):
        if any("\u3400" <= ch <= "\u9fff" for ch in segment):
            if len(segment) == 1:
                tokens.append(segment)
            else:
                tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
        else:
            tokens.append(segment)
    return tokens


@dataclass(frozen=True)
class SearchResult:
    memory_id: str
    score: float
    text: str


class BM25Index:
    """A small, dependency-free BM25 index over records with `id` and `text`."""

    def __init__(
        self,
        memories: Sequence[Mapping[str, str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.k1 = float(k1)
        self.b = float(b)
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._doc_lengths: list[int] = []
        self._document_frequency: Counter[str] = Counter()
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        seen_ids: set[str] = set()
        for record in memories:
            if "id" not in record or "text" not in record:
                raise ValueError("each memory must contain 'id' and 'text'")
            memory_id = str(record["id"])
            text = record["text"]
            if not memory_id:
                raise ValueError("memory id must not be empty")
            if not isinstance(text, str):
                raise TypeError(f"text for memory {memory_id!r} must be a string")
            if memory_id in seen_ids:
                raise ValueError(f"duplicate memory id: {memory_id}")
            seen_ids.add(memory_id)

            term_freq = Counter(tokenize(text))
            doc_index = len(self._ids)
            self._ids.append(memory_id)
            self._texts.append(text)
            self._doc_lengths.append(sum(term_freq.values()))

            for term, tf in term_freq.items():
                self._document_frequency[term] += 1
                self._postings[term].append((doc_index, tf))

        self._document_count = len(self._ids)
        self._average_doc_length = (
            sum(self._doc_lengths) / self._document_count
            if self._document_count
            else 0.0
        )

    @property
    def document_count(self) -> int:
        return self._document_count

    @property
    def average_document_length(self) -> float:
        return self._average_doc_length

    def search_with_stats(
        self, query: str, top_k: int = 10
    ) -> tuple[list[SearchResult], int]:
        """Return ranked results and the number of documents matching query terms."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if top_k == 0 or self._document_count == 0:
            return [], 0

        query_terms = set(tokenize(query))
        if not query_terms:
            return [], 0

        scores: dict[int, float] = defaultdict(float)
        n_docs = self._document_count
        avgdl = self._average_doc_length or 1.0

        for term in query_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = self._document_frequency[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_index, tf in postings:
                doc_len = self._doc_lengths[doc_index]
                norm = tf + self.k1 * (1.0 - self.b + self.b * doc_len / avgdl)
                scores[doc_index] += idf * (tf * (self.k1 + 1.0)) / norm

        candidate_count = len(scores)
        ranked = sorted(
            (
                SearchResult(self._ids[i], float(score), self._texts[i])
                for i, score in scores.items()
                if score > 0.0
            ),
            key=lambda result: (-result.score, result.memory_id),
        )
        return ranked[:top_k], candidate_count

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Return top-k positive-scoring memories, sorted by score then ID."""
        results, _ = self.search_with_stats(query, top_k=top_k)
        return results


def cosine_similarity_search(
    query_vector: Sequence[float],
    vectors_by_id: Mapping[str, Sequence[float]],
    top_k: int = 10,
) -> list[SearchResult]:
    """Search externally precomputed vectors without loading an embedding model.

    This adapter does not create embeddings. `vectors_by_id` must map memory IDs
    to vectors created elsewhere. Returned text is empty because this function
    receives vectors only.
    """
    if not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if top_k == 0:
        return []
    if not query_vector:
        raise ValueError("query_vector must not be empty")

    query = [float(value) for value in query_vector]
    query_norm = math.sqrt(sum(value * value for value in query))
    if query_norm == 0:
        raise ValueError("query_vector must have non-zero norm")

    results: list[SearchResult] = []
    for memory_id, raw_vector in vectors_by_id.items():
        vector = [float(value) for value in raw_vector]
        if len(vector) != len(query):
            raise ValueError(f"dimension mismatch for memory {memory_id!r}")
        norm = math.sqrt(sum(value * value for value in vector))
        score = (
            sum(left * right for left, right in zip(query, vector)) / (query_norm * norm)
            if norm
            else 0.0
        )
        results.append(SearchResult(str(memory_id), score, ""))

    results.sort(key=lambda result: (-result.score, result.memory_id))
    return results[:top_k]
