"""
Core RAG retriever for Multica/OpenCode.
Implements HIT/WARM/COLD retrieval cascade with workspace isolation.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from .embeddings import MockEmbeddingModel, bm25_score, cosine_similarity, reciprocal_rank_fusion
from .permissions import AuditLog, Document, SemanticCache, WorkspacePermissionLayer

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """A retrieved document with score and source tier."""
    document: Document
    score: float
    tier: str  # HIT, WARM, COLD
    explanation: str = ""


@dataclass
class RAGContext:
    """Final context returned by RAG retrieval."""
    query: str
    workspace_id: str
    results: list[RetrievalResult]
    metadata_hits: dict[str, Any] = field(default_factory=dict)
    token_estimate: int = 0
    cache_hit: bool = False


class InMemoryVectorStore:
    """Simple in-memory vector store for prototype and tests."""

    def __init__(self, embedding_model: MockEmbeddingModel = None):
        self.embedding_model = embedding_model or MockEmbeddingModel()
        self.documents: dict[str, Document] = {}

    def add(self, document: Document):
        if document.embedding is None:
            document.embedding = self.embedding_model.embed(document.content)
        self.documents[document.id] = document

    def add_many(self, documents: list[Document]):
        for doc in documents:
            self.add(doc)

    def similarity_search(self, query: str, workspace_id: str,
                          top_k: int = 10) -> list[tuple[Document, float]]:
        """Search with workspace filter applied BEFORE ranking."""
        query_embedding = self.embedding_model.embed(query)

        # Filter first (security-critical)
        candidates = [
            doc for doc in self.documents.values()
            if doc.workspace_id == workspace_id
        ]

        scored = []
        for doc in candidates:
            if doc.embedding is None:
                continue
            score = cosine_similarity(query_embedding, doc.embedding)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def bm25_search(self, query: str, workspace_id: str,
                    top_k: int = 10) -> list[tuple[Document, float]]:
        """Sparse retrieval with workspace filter applied first."""
        query_terms = query.lower().split()
        candidates = [
            doc for doc in self.documents.values()
            if doc.workspace_id == workspace_id
        ]

        scored = []
        for doc in candidates:
            score = bm25_score(query_terms, doc.content)
            if score > 0:
                scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class RAGRetriever:
    """Multica/OpenCode RAG retriever with three-tier cascade."""

    def __init__(self, workspace_id: str, agent_id: str = "agent-default"):
        self.workspace_id = workspace_id
        self.agent_id = agent_id
        self.vector_store = InMemoryVectorStore()
        self.permissions = WorkspacePermissionLayer()
        self.permissions.grant_access(agent_id, workspace_id)
        self.cache = SemanticCache()
        self.audit_log = AuditLog()
        self.metadata_store: dict[str, dict[str, Any]] = {}

    def index_documents(self, documents: list[Document]):
        """Index documents after verifying workspace scope."""
        for doc in documents:
            if doc.workspace_id != self.workspace_id:
                logger.warning(
                    "Skipping doc %s from foreign workspace %s",
                    doc.id, doc.workspace_id
                )
                continue
            self.vector_store.add(doc)

    def set_metadata(self, issue_id: str, key: str, value: Any):
        self.metadata_store.setdefault(issue_id, {})[key] = value

    def get_context(self, query: str, issue_id: str = None,
                    max_tokens: int = 2000, top_k: int = 5) -> RAGContext:
        """Retrieve context using HIT → WARM → COLD cascade."""
        self.permissions.enforce(self.agent_id, self.workspace_id)

        # Cache check (tenant-scoped)
        cached = self.cache.get(self.workspace_id, query)
        if cached:
            cached.cache_hit = True
            return cached

        results: list[RetrievalResult] = []
        metadata_hits = {}

        # HIT tier: deterministic metadata lookup
        if issue_id and issue_id in self.metadata_store:
            metadata_hits = self.metadata_store[issue_id]
            for key, value in metadata_hits.items():
                doc = Document(
                    id=f"metadata:{issue_id}:{key}",
                    workspace_id=self.workspace_id,
                    content=f"{key}: {value}",
                    content_type="metadata",
                    metadata={"issue_id": issue_id, "key": key},
                )
                results.append(RetrievalResult(
                    document=doc,
                    score=1.0,
                    tier="HIT",
                    explanation="Deterministic metadata lookup"
                ))

        # WARM tier: BM25
        bm25_results = self.vector_store.bm25_search(query, self.workspace_id, top_k=top_k * 2)

        # COLD tier: semantic search
        semantic_results = self.vector_store.similarity_search(query, self.workspace_id, top_k=top_k * 2)

        # Merge WARM + COLD via RRF
        bm25_ids = [doc.id for doc, _ in bm25_results]
        semantic_ids = [doc.id for doc, _ in semantic_results]
        fused = reciprocal_rank_fusion([bm25_ids, semantic_ids])

        doc_by_id = {doc.id: doc for doc, _ in bm25_results + semantic_results}
        for doc_id, fused_score in fused[:top_k]:
            doc = doc_by_id[doc_id]
            tier = "WARM+COLD" if doc_id in bm25_ids and doc_id in semantic_ids else (
                "WARM" if doc_id in bm25_ids else "COLD"
            )
            results.append(RetrievalResult(
                document=doc,
                score=fused_score,
                tier=tier,
                explanation="RRF merged retrieval"
            ))

        # Token budget enforcement
        final_results = self._fit_token_budget(results, max_tokens)
        token_estimate = sum(self._estimate_tokens(r.document.content) for r in final_results)

        # Audit log
        self.audit_log.record(
            agent_id=self.agent_id,
            workspace_id=self.workspace_id,
            query=query,
            chunk_ids=[r.document.id for r in final_results],
        )

        context = RAGContext(
            query=query,
            workspace_id=self.workspace_id,
            results=final_results,
            metadata_hits=metadata_hits,
            token_estimate=token_estimate,
            cache_hit=False,
        )

        self.cache.set(self.workspace_id, query, context)
        return context

    def _fit_token_budget(self, results: list[RetrievalResult],
                          max_tokens: int) -> list[RetrievalResult]:
        """Greedily fit results into token budget."""
        fitted = []
        used = 0
        for result in sorted(results, key=lambda r: r.score, reverse=True):
            tokens = self._estimate_tokens(result.document.content)
            if used + tokens <= max_tokens:
                fitted.append(result)
                used += tokens
        return fitted

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
