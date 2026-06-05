"""
Permission layer for workspace-scoped RAG retrieval.
Prevents cross-workspace leakage and implements security controls.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


class SecurityViolation(Exception):
    """Raised when RAG security boundary is violated."""


@dataclass
class Document:
    """A retrievable document chunk."""
    id: str
    workspace_id: str
    content: str
    content_type: str
    embedding: list[float] | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalEvent:
    """Audit event for retrieval."""
    agent_id: str
    workspace_id: str
    query_hash: str
    chunk_ids: list[str]
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class SecretFilter:
    """Pre-embedding secret redaction."""

    PATTERNS = {
        "api_key": r"(?:api[_-]?key|apikey)\s*[:=]\s*['\"]?[\w\-]{20,}",
        "password": r"(?:password|passwd|pwd)\s*[:=]\s*['\"]?[^\s'\"]{8,}",
        "token": r"(?:token|bearer|auth)\s*[:=]\s*['\"]?[\w\-.]{20,}",
        "private_key": r"-----BEGIN (?:RSA |EC |DSA )?PRIVATE KEY-----",
        "email_pii": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    }

    def redact(self, text: str) -> tuple[str, list[str]]:
        """Redact secrets, return cleaned text and list of redacted types."""
        redacted_types = []
        result = text

        for secret_type, pattern in self.PATTERNS.items():
            if re.search(pattern, result, re.IGNORECASE):
                result = re.sub(
                    pattern,
                    f"[REDACTED_{secret_type.upper()}]",
                    result,
                    flags=re.IGNORECASE,
                )
                redacted_types.append(secret_type)

        return result, redacted_types


class WorkspacePermissionLayer:
    """
    Permission layer that enforces workspace isolation before retrieval.
    Simulates DB-level RLS for local tests.
    """

    def __init__(self):
        self.allowed_workspaces_by_agent: dict[str, set[str]] = {}

    def grant_access(self, agent_id: str, workspace_id: str):
        self.allowed_workspaces_by_agent.setdefault(agent_id, set()).add(workspace_id)

    def revoke_access(self, agent_id: str, workspace_id: str):
        if agent_id in self.allowed_workspaces_by_agent:
            self.allowed_workspaces_by_agent[agent_id].discard(workspace_id)

    def can_access(self, agent_id: str, workspace_id: str) -> bool:
        return workspace_id in self.allowed_workspaces_by_agent.get(agent_id, set())

    def enforce(self, agent_id: str, workspace_id: str):
        if not self.can_access(agent_id, workspace_id):
            raise SecurityViolation(
                f"Agent {agent_id} is not authorized for workspace {workspace_id}"
            )

    def filter_documents(self, documents: list[Document], workspace_id: str) -> list[Document]:
        """Filter documents by workspace BEFORE retrieval ranking."""
        return [d for d in documents if d.workspace_id == workspace_id]


class SemanticCache:
    """Tenant-scoped semantic cache."""

    def __init__(self):
        self._cache: dict[str, object] = {}

    def _key(self, workspace_id: str, query: str) -> str:
        query_hash = hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]
        return f"{workspace_id}:{query_hash}"

    def get(self, workspace_id: str, query: str):
        """Get cached result scoped to workspace."""
        return self._cache.get(self._key(workspace_id, query))

    def set(self, workspace_id: str, query: str, value):
        """Store cached result scoped to workspace."""
        self._cache[self._key(workspace_id, query)] = value

    def assert_no_collision(self, query: str, workspace_a: str, workspace_b: str) -> bool:
        """Verify same query generates different cache keys across workspaces."""
        return self._key(workspace_a, query) != self._key(workspace_b, query)


class AuditLog:
    """Append-only retrieval audit log."""

    def __init__(self):
        self.events: list[RetrievalEvent] = []

    def record(self, agent_id: str, workspace_id: str,
               query: str, chunk_ids: list[str]):
        event = RetrievalEvent(
            agent_id=agent_id,
            workspace_id=workspace_id,
            query_hash=hashlib.sha256(query.encode()).hexdigest()[:16],
            chunk_ids=chunk_ids,
        )
        self.events.append(event)

    def get_events(self, agent_id: str = None, workspace_id: str = None) -> list[RetrievalEvent]:
        events = self.events
        if agent_id:
            events = [e for e in events if e.agent_id == agent_id]
        if workspace_id:
            events = [e for e in events if e.workspace_id == workspace_id]
        return events

    def detect_anomalies(self, query_threshold: int = 100) -> list[dict]:
        """Detect suspicious retrieval patterns."""
        by_agent: dict[str, list[RetrievalEvent]] = {}
        for event in self.events:
            by_agent.setdefault(event.agent_id, []).append(event)

        anomalies = []
        for agent_id, events in by_agent.items():
            workspaces = {e.workspace_id for e in events}
            if len(events) > query_threshold:
                anomalies.append({
                    "agent_id": agent_id,
                    "type": "high_volume",
                    "count": len(events),
                })
            if len(workspaces) > 1:
                anomalies.append({
                    "agent_id": agent_id,
                    "type": "cross_workspace",
                    "workspace_count": len(workspaces),
                })

        return anomalies
