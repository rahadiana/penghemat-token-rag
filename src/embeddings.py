"""
Embeddings module for Penghemat Token RAG system.
Handles code chunking, embedding generation, and similarity computation.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A document chunk ready for embedding."""
    text: str
    doc_id: str
    chunk_index: int
    content_type: str  # "issue", "comment", "code", "todo"
    metadata: dict = field(default_factory=dict)
    start_line: int = 0
    end_line: int = 0

    @property
    def chunk_id(self) -> str:
        content_hash = hashlib.md5(self.text.encode()).hexdigest()[:8]
        return f"{self.doc_id}:{self.chunk_index}:{content_hash}"

    def __len__(self) -> int:
        return len(self.text.split())


class TextChunker:
    """Chunk text documents into retrieval-ready chunks."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_issue(self, issue: dict) -> list[Chunk]:
        """Chunk an issue description into overlapping windows."""
        text = issue.get("description", "")
        title = issue.get("title", "")
        issue_id = issue.get("id", "unknown")

        if not text:
            return []

        # Prepend title as context
        full_text = f"Title: {title}\n\n{text}"
        chunks = self._sliding_window(full_text)

        return [
            Chunk(
                text=chunk,
                doc_id=issue_id,
                chunk_index=i,
                content_type="issue",
                metadata={
                    "title": title,
                    "status": issue.get("status"),
                    "priority": issue.get("priority"),
                    "workspace_id": issue.get("workspace_id"),
                    "project_id": issue.get("project_id"),
                },
            )
            for i, chunk in enumerate(chunks)
        ]

    def chunk_comment(self, comment: dict, issue_id: str) -> Chunk:
        """One comment = one chunk (already dense)."""
        return Chunk(
            text=comment.get("content", ""),
            doc_id=issue_id,
            chunk_index=0,
            content_type="comment",
            metadata={
                "comment_id": comment.get("id"),
                "author_type": comment.get("author_type"),
                "parent_id": comment.get("parent_id"),
                "created_at": comment.get("created_at"),
                "workspace_id": comment.get("workspace_id"),
            },
        )

    def chunk_todo(self, todo: dict, issue_id: str) -> Optional[Chunk]:
        """Extract WHERE, WHY, EXPECTED fields from todo content."""
        content = todo.get("content", "")
        if not content:
            return None

        # Parse structured todo format: "[WHERE] [HOW] to [WHY] - expect [RESULT]"
        where = ""
        why = ""
        expected = ""

        if " to " in content and " - expect " in content:
            parts = content.split(" to ", 1)
            where_part = parts[0].strip()
            rest = parts[1].split(" - expect ", 1)
            why = rest[0].strip() if len(rest) > 0 else ""
            expected = rest[1].strip() if len(rest) > 1 else ""
            where = where_part

        return Chunk(
            text=content,
            doc_id=issue_id,
            chunk_index=0,
            content_type="todo",
            metadata={
                "todo_id": todo.get("id"),
                "status": todo.get("status"),
                "priority": todo.get("priority"),
                "where": where,
                "why": why,
                "expected": expected,
            },
        )

    def _sliding_window(self, text: str) -> list[str]:
        """Split text into overlapping windows of chunk_size tokens."""
        tokens = text.split()
        chunks = []
        i = 0

        while i < len(tokens):
            end = min(i + self.chunk_size, len(tokens))
            chunk = " ".join(tokens[i:end])
            chunks.append(chunk)

            if end == len(tokens):
                break

            i += self.chunk_size - self.overlap

        return chunks if chunks else [text]


class MockEmbeddingModel:
    """
    Mock embedding model for testing without API keys.
    Replaces: text-embedding-3-small, voyage-code-2, stella_en_400M_v5.
    """

    DIM = 1536

    def embed(self, text: str) -> list[float]:
        """Generate deterministic mock embedding based on text hash."""
        import math
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16)
        embedding = []
        for i in range(self.DIM):
            val = math.sin(seed * (i + 1)) * math.cos(seed / (i + 1))
            embedding.append(val)

        # Normalize
        magnitude = math.sqrt(sum(v * v for v in embedding))
        if magnitude > 0:
            embedding = [v / magnitude for v in embedding]

        return embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")

    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def bm25_score(query_terms: list[str], document: str,
               k1: float = 1.5, b: float = 0.75,
               avg_dl: float = 200.0) -> float:
    """BM25 relevance score for a query-document pair."""
    doc_terms = document.lower().split()
    doc_len = len(doc_terms)

    score = 0.0
    for term in query_terms:
        term = term.lower()
        tf = doc_terms.count(term)
        if tf == 0:
            continue

        # Simplified IDF (using tf as proxy)
        idf = 1.0 + (1.0 / (tf + 1))

        # BM25 TF component
        tf_component = (tf * (k1 + 1)) / (
            tf + k1 * (1 - b + b * doc_len / avg_dl)
        )

        score += idf * tf_component

    return score


def reciprocal_rank_fusion(
    result_lists: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.
    Returns (doc_id, score) pairs sorted by fused score (desc).
    """
    scores: dict[str, float] = {}
    for results in result_lists:
        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
