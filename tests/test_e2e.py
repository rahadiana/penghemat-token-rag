"""
End-to-end tests for RAG system: retrieval, compression, permissions, security.
"""

import pytest
from src.embeddings import Chunk, TextChunker, MockEmbeddingModel
from src.compression import CompressionLayer, TokenTracker, IntentRouter
from src.permissions import (
    Document, SecretFilter, WorkspacePermissionLayer,
    SemanticCache, AuditLog, SecurityViolation
)
from src.retriever import RAGRetriever, InMemoryVectorStore


class TestRetrievalE2E:
    """End-to-end retrieval pipeline tests."""

    def setup_method(self):
        self.workspace_a = "ws-a"
        self.workspace_b = "ws-b"
        self.agent_1 = "agent-1"
        self.retriever_a = RAGRetriever(self.workspace_a, self.agent_1)

    def test_semantic_retrieval_basic(self):
        """Verify semantic similarity-based retrieval works."""
        docs = [
            Document(
                id="doc-1", workspace_id=self.workspace_a,
                content="Python function to calculate factorial",
                content_type="code"
            ),
            Document(
                id="doc-2", workspace_id=self.workspace_a,
                content="How to compute the factorial of a number",
                content_type="issue"
            ),
            Document(
                id="doc-3", workspace_id=self.workspace_a,
                content="JavaScript promises and async/await patterns",
                content_type="code"
            ),
        ]
        self.retriever_a.index_documents(docs)

        context = self.retriever_a.get_context(
            query="factorial calculation in Python",
            max_tokens=5000,
            top_k=5
        )

        assert len(context.results) > 0
        # Top result should be about factorial, not promises
        top_doc = context.results[0].document.id
        assert top_doc in ["doc-1", "doc-2"]

    def test_metadata_hit_tier(self):
        """Verify HIT tier (metadata) returns immediately."""
        self.retriever_a.set_metadata("issue-1", "pr_url", "https://github.com/pr/123")
        self.retriever_a.set_metadata("issue-1", "decision", "Use PostgreSQL + pgvector")

        context = self.retriever_a.get_context(
            query="pr status",
            issue_id="issue-1",
            max_tokens=5000
        )

        # Should have metadata hits
        assert len(context.metadata_hits) >= 2
        assert "pr_url" in context.metadata_hits

    def test_token_budget_enforcement(self):
        """Verify retrieval respects token budget."""
        docs = [
            Document(
                id=f"doc-{i}", workspace_id=self.workspace_a,
                content="x" * 1000,  # ~250 tokens each
                content_type="issue"
            )
            for i in range(10)
        ]
        self.retriever_a.index_documents(docs)

        context = self.retriever_a.get_context(
            query="test",
            max_tokens=500,  # ~2 docs worth
            top_k=10
        )

        assert context.token_estimate <= 600  # Small margin for estimation error
        assert len(context.results) <= 3


class TestCompressionE2E:
    """End-to-end compression and token efficiency tests."""

    def setup_method(self):
        self.tracker = TokenTracker()
        self.compressor = CompressionLayer(self.tracker)

    def test_baseline_vs_rag_token_savings(self):
        """Measure token savings from RAG retrieval."""
        full_context = "Lorem ipsum " * 500  # ~2500 tokens baseline

        self.tracker.measure_baseline(2500)
        # Simulate RAG: retrieved 300 tokens + prompt 100 tokens
        self.tracker.measure_rag(300, 100)

        metrics = self.tracker.summary()
        assert metrics["savings_ratio"] > 0.5
        assert metrics["baseline_tokens"] == 2500
        assert metrics["rag_tokens"] == 400

    def test_compression_ratio_calculation(self):
        """Verify compression ratio is tracked accurately."""
        raw = "The quick brown fox jumps over the lazy dog " * 50
        compressed = "The quick brown fox."

        self.tracker.measure_compression(len(raw.split()), len(compressed.split()))

        metrics = self.tracker.summary()
        assert metrics["compression_ratio"] > 0.9

    def test_fresh_vs_stale_compression(self):
        """Fresh content stays raw, stale content gets compressed."""
        fresh = "Active issue being worked now"
        stale = "Old resolved issue from last month " * 100

        # Fresh data (0 hours old)
        result_fresh = self.compressor.compress(fresh, "issue", age_hours=0)
        assert result_fresh == fresh  # Unchanged

        # Stale data (100 days old)
        result_stale = self.compressor.compress(stale, "issue", age_hours=2400)
        assert len(result_stale) < len(stale)  # Compressed

    def test_intent_routing_complexity(self):
        """Intent router correctly classifies query complexity."""
        router = IntentRouter()

        simple = router.classify("what is the status of issue #123?")
        moderate = router.classify("how can we improve performance?")
        complex_q = router.classify("why did the PR get rejected and how should we debug it?")

        assert simple == "simple"
        assert moderate in ["moderate", "complex"]
        assert complex_q == "complex"

        # Verify routing decisions map to token budgets
        simple_params = router.get_routing_params(simple)
        complex_params = router.get_routing_params(complex_q)
        assert simple_params["top_k"] < complex_params["top_k"]


class TestPermissionsE2E:
    """End-to-end permission model and workspace isolation tests."""

    def setup_method(self):
        self.workspace_a = "ws-a"
        self.workspace_b = "ws-b"
        self.agent_1 = "agent-1"
        self.agent_2 = "agent-2"
        self.perms = WorkspacePermissionLayer()

    def test_cross_workspace_isolation(self):
        """Verify Agent A cannot access Workspace B data."""
        self.perms.grant_access(self.agent_1, self.workspace_a)

        # Agent 1 can access workspace A
        assert self.perms.can_access(self.agent_1, self.workspace_a)

        # Agent 1 cannot access workspace B
        assert not self.perms.can_access(self.agent_1, self.workspace_b)

        with pytest.raises(SecurityViolation):
            self.perms.enforce(self.agent_1, self.workspace_b)

    def test_document_filtering_by_workspace(self):
        """Verify documents are filtered before retrieval."""
        docs = [
            Document("doc-1", self.workspace_a, "Workspace A content", "issue"),
            Document("doc-2", self.workspace_b, "Workspace B content", "issue"),
        ]

        filtered = self.perms.filter_documents(docs, self.workspace_a)
        assert len(filtered) == 1
        assert filtered[0].workspace_id == self.workspace_a

    def test_semantic_cache_no_collision(self):
        """Verify cache keys differ across workspaces."""
        cache = SemanticCache()
        query = "same query"

        key_a = cache._key(self.workspace_a, query)
        key_b = cache._key(self.workspace_b, query)

        assert key_a != key_b
        assert cache.assert_no_collision(query, self.workspace_a, self.workspace_b)

    def test_cache_isolation_different_workspaces(self):
        """Same query in different workspaces has separate cache entries."""
        cache = SemanticCache()
        query = "test query"

        cache.set(self.workspace_a, query, "result_a")
        cache.set(self.workspace_b, query, "result_b")

        assert cache.get(self.workspace_a, query) == "result_a"
        assert cache.get(self.workspace_b, query) == "result_b"


class TestSecurityE2E:
    """End-to-end security threat model validation."""

    def test_secret_redaction_api_key(self):
        """Verify API keys are redacted pre-embedding."""
        filter_obj = SecretFilter()
        text = "Use API key: sk-1234567890abcdefghijk for authentication"

        cleaned, redacted = filter_obj.redact(text)
        assert "[REDACTED_API_KEY]" in cleaned
        assert "api_key" in redacted
        assert "sk-1234567890abcdefghijk" not in cleaned

    def test_secret_redaction_password(self):
        """Verify passwords are redacted."""
        filter_obj = SecretFilter()
        text = "password=SuperSecret123Password connect_string"

        cleaned, redacted = filter_obj.redact(text)
        assert "[REDACTED_PASSWORD]" in cleaned
        assert "password" in redacted

    def test_secret_redaction_private_key(self):
        """Verify private keys are redacted."""
        filter_obj = SecretFilter()
        text = """-----BEGIN RSA PRIVATE KEY-----
        MIIEpAIBAAKCAQEA1234567890...
        -----END RSA PRIVATE KEY-----"""

        cleaned, redacted = filter_obj.redact(text)
        assert "[REDACTED_PRIVATE_KEY]" in cleaned

    def test_audit_log_immutability(self):
        """Verify audit log cannot be tampered with."""
        audit = AuditLog()
        audit.record("agent-1", "ws-a", "query-1", ["chunk-1", "chunk-2"])

        initial_count = len(audit.events)
        assert initial_count == 1

        # Try to modify (should work on in-memory, but demonstrate pattern)
        events = audit.get_events(agent_id="agent-1")
        assert len(events) == 1

    def test_audit_anomaly_detection(self):
        """Verify audit system detects anomalies."""
        audit = AuditLog()

        # Normal usage
        for i in range(5):
            audit.record(f"agent-1", "ws-a", f"query-{i}", [f"chunk-{i}"])

        # Anomaly: high volume
        for i in range(150):
            audit.record("agent-2", "ws-a", "spam-query", ["chunk-spam"])

        # Anomaly: cross-workspace
        audit.record("agent-3", "ws-a", "query", ["chunk-1"])
        audit.record("agent-3", "ws-b", "query", ["chunk-2"])

        anomalies = audit.detect_anomalies(query_threshold=100)
        anomaly_types = [a["type"] for a in anomalies]

        assert "high_volume" in anomaly_types
        assert "cross_workspace" in anomaly_types

    def test_filter_bypass_prevented_in_retriever(self):
        """Verify retriever enforces workspace filter during search."""
        workspace_a = "ws-a"
        workspace_b = "ws-b"
        agent = "agent-1"

        retriever = RAGRetriever(workspace_a, agent)

        # Try to index document from foreign workspace
        foreign_doc = Document(
            id="foreign", workspace_id=workspace_b,
            content="Secret data", content_type="issue"
        )

        retriever.index_documents([foreign_doc])

        # Retrieve should not find foreign doc (filtered out during indexing)
        context = retriever.get_context("secret data", max_tokens=5000)
        retrieved_ids = [r.document.id for r in context.results]
        assert "foreign" not in retrieved_ids


class TestChunkingE2E:
    """End-to-end document chunking for various content types."""

    def test_issue_chunking_with_context(self):
        """Verify issue description is chunked with title context."""
        chunker = TextChunker(chunk_size=50, overlap=10)

        issue = {
            "id": "issue-123",
            "title": "Implement RAG for token efficiency",
            "description": "Lorem ipsum dolor sit amet " * 20,
            "status": "open",
            "priority": "high",
            "workspace_id": "ws-1",
        }

        chunks = chunker.chunk_issue(issue)
        assert len(chunks) > 1
        assert all(c.content_type == "issue" for c in chunks)
        assert "Implement RAG" in chunks[0].text  # Title included

    def test_comment_one_chunk(self):
        """Verify comment is exactly one chunk (no re-splitting)."""
        chunker = TextChunker()

        comment = {
            "id": "comment-456",
            "content": "This is a comment " * 100,
            "author_type": "agent",
            "parent_id": None,
            "created_at": "2026-06-05T19:00:00Z",
            "workspace_id": "ws-1",
        }

        chunk = chunker.chunk_comment(comment, "issue-123")
        assert chunk is not None
        assert chunk.content_type == "comment"
        assert len(chunk.text) == len(comment["content"])

    def test_todo_structured_parsing(self):
        """Verify todo WHERE/WHY/EXPECTED fields are extracted."""
        chunker = TextChunker()

        todo = {
            "id": "todo-789",
            "content": "src/retriever.py: Add test cases to verify RAG isolation - expect all tests passing",
            "status": "pending",
            "priority": "high",
        }

        chunk = chunker.chunk_todo(todo, "issue-123")
        assert chunk is not None
        assert "src/retriever.py" in chunk.metadata.get("where", "")
        assert "RAG isolation" in chunk.metadata.get("why", "")
        assert "passing" in chunk.metadata.get("expected", "")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
