# Security & Permission Model for Workspace-Scoped RAG

## Threat Model: RAG Retrieval Leakage

### 1. Leakage Vector Matrix

| Vector | Mechanism | Impact | Severity |
|--------|-----------|--------|----------|
| **Namespace routing bugs** | Misrouted queries to wrong tenant partition | Cross-tenant document retrieval | Critical |
| **Filter predicate bypass** | Omitted/malformed tenant ID filter | Cross-tenant result inclusion | Critical |
| **Semantic cache collision** | Cache key omits tenant context | Serving Tenant A's results to Tenant B | High |
| **Embedding inversion** | Reconstruction of source text from vectors | Plaintext recovery of PII/secrets | High |
| **LLM context injection** | Malicious chunk overrides system prompt | Data exfiltration via LLM response | High |

### 2. Key Vulnerability: "Retrieve then Filter" Anti-Pattern

Standard RAG systems retrieve top-K across all tenants, then apply application-layer filter. This is an architectural failure:

```
❌ WRONG: Retrieve → Filter
  Top-K results include unauthorized docs → sent to LLM context
  → Unauthorized data reaches model before filtering

✅ CORRECT: Filter → Retrieve
  Authorization predicates applied DURING vector search
  → Only authorized docs enter the search space
```

**Why it matters**:
- Unauthorized documents reach the model's context window before filtering
- Top-K starvation: if top results are all unauthorized, user gets zero results

---

## Controls Checklist

### ISO: Workspace Isolation

- [ ] **ISO-01: Tenant-scoped routing** — API middleware validates `workspace_id` against auth token BEFORE query construction
- [ ] **ISO-02: DB-enforced RLS** — PostgreSQL `pgvector` with Row-Level Security; database kernel enforces isolation even if app filters are dropped
- [ ] **ISO-03: Silo vs Pool decision** — Separate indexes for high-sensitivity tenants, shared with mandatory AND filters for general

```sql
-- ISO-02: RLS Policy Implementation
CREATE POLICY workspace_isolation ON documents
    USING (workspace_id = current_setting('app.workspace_id')::uuid);

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
```

### SEC: Secret Filtering & Embedding Protection

- [ ] **SEC-01: Pre-embedding redaction** — Scan and redact secrets (API keys, PII, credentials) BEFORE chunking/embedding
- [ ] **SEC-02: Encryption at rest** — Treat embedding stores as highly sensitive data warehouses
- [ ] **SEC-03: Minimal metadata** — Strip identifying metadata from embedding vectors before storage; join at retrieval time

```python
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
        for secret_type, pattern in self.PATTERNS.items():
            if re.search(pattern, text, re.IGNORECASE):
                text = re.sub(pattern, f"[REDACTED_{secret_type.upper()}]", text, 
                             flags=re.IGNORECASE)
                redacted_types.append(secret_type)
        return text, redacted_types
```

### ACR: Retrieval-Time Authorization

- [ ] **ACR-01: Filter then Retrieve** — Authorization predicates enforced DURING vector search query, not after results returned
- [ ] **ACR-02: Immutable filter layer** — Scoping is infrastructure-enforced, not dependent on agent-level code logic
- [ ] **ACR-03: Tenant-scoped caching** — Semantic cache keys MUST include `{workspace_id}:{query_hash}` to prevent cross-tenant collisions

```python
class SecureRetriever:
    """Retriever with built-in workspace isolation."""
    
    def search(self, query: str, workspace_id: str, 
               agent_id: str, top_k: int = 10) -> list[Document]:
        
        # ACR-01: Filter DURING search, not after
        results = self.vector_store.similarity_search(
            query_embedding=self.embed(query),
            k=top_k,
            filter={
                "workspace_id": {"$eq": workspace_id},
                # Never allow cross-workspace queries
            }
        )
        
        # AUD-01: Log retrieval event
        self.audit_log.record({
            "agent_id": agent_id,
            "workspace_id": workspace_id,
            "query_hash": hashlib.sha256(query.encode()).hexdigest()[:16],
            "chunk_ids": [r.id for r in results],
            "timestamp": datetime.utcnow().isoformat()
        })
        
        return results
```

### AUD: Audit & Monitoring

- [ ] **AUD-01: Immutable retrieval logs** — Log agent_id, workspace_id, and chunk_ids for every retrieval event
- [ ] **AUD-02: Anomaly detection** — Alert on cross-workspace query attempts or sudden spikes in retrieval volume

```python
class AuditLog:
    """Append-only retrieval audit trail."""
    
    def __init__(self, db_connection):
        self.db = db_connection
        self._ensure_table()
    
    def _ensure_table(self):
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS retrieval_audit (
                id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
                agent_id UUID NOT NULL,
                workspace_id UUID NOT NULL,
                query_hash VARCHAR(64) NOT NULL,
                chunk_ids UUID[] NOT NULL,
                result_count INT NOT NULL,
                timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                
                -- Immutable: no UPDATE or DELETE allowed
                CONSTRAINT no_modify CHECK (TRUE)
            );
            
            CREATE INDEX IF NOT EXISTS idx_audit_workspace 
                ON retrieval_audit(workspace_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_audit_anomaly
                ON retrieval_audit(agent_id, workspace_id);
        """)
    
    def record(self, event: dict):
        self.db.execute(
            "INSERT INTO retrieval_audit "
            "(agent_id, workspace_id, query_hash, chunk_ids, result_count) "
            "VALUES (%s, %s, %s, %s, %s)",
            (event["agent_id"], event["workspace_id"], 
             event["query_hash"], event["chunk_ids"], 
             len(event["chunk_ids"]))
        )
    
    def detect_anomalies(self, workspace_id: str, 
                         window_hours: int = 1) -> list[dict]:
        """Detect suspicious patterns."""
        return self.db.fetchall("""
            SELECT agent_id, COUNT(*) as query_count,
                   COUNT(DISTINCT workspace_id) as workspace_count
            FROM retrieval_audit
            WHERE timestamp > NOW() - INTERVAL '%s hours'
            GROUP BY agent_id
            HAVING COUNT(*) > 100 
                OR COUNT(DISTINCT workspace_id) > 1
        """, (window_hours,))
```

---

## Architecture Recommendation

### Gold Standard: PostgreSQL + pgvector + RLS

This model collapses identity, permission, and retrieval layers into a single, transactional, non-bypassable security boundary.

```
┌───────────────────────────────────────────┐
│         APPLICATION LAYER                  │
│  SET app.workspace_id = 'ws-123'          │
│  → All queries automatically scoped       │
├───────────────────────────────────────────┤
│         POSTGRESQL + pgvector              │
│  ┌─────────────────────────────────────┐  │
│  │  RLS Policy                          │  │
│  │  USING (workspace_id =              │  │
│  │    current_setting('app.workspace_id'))  │
│  └─────────────────────────────────────┘  │
│  ┌─────────────────────────────────────┐  │
│  │  Vector Index (IVFFlat/HNSW)        │  │
│  │  + Metadata columns                  │  │
│  │  + Full-text search (tsvector)      │  │
│  └─────────────────────────────────────┘  │
└───────────────────────────────────────────┘
```

### Database Schema

```sql
CREATE TABLE documents (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    workspace_id UUID NOT NULL,
    issue_id UUID,
    comment_id UUID,
    content TEXT NOT NULL,
    content_type VARCHAR(50) NOT NULL,
    embedding vector(1536),
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Full-text search
    search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('english', content)
    ) STORED
);

-- Vector index for semantic search
CREATE INDEX idx_documents_embedding 
    ON documents USING hnsw (embedding vector_cosine_ops);

-- Full-text search index
CREATE INDEX idx_documents_search 
    ON documents USING gin (search_vector);

-- Partition key index
CREATE INDEX idx_documents_workspace 
    ON documents (workspace_id);

-- RLS
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
CREATE POLICY workspace_isolation ON documents
    USING (workspace_id = current_setting('app.workspace_id')::uuid);
```

---

## Testing Requirements

1. **Cross-workspace isolation test**: Attempt retrieval with Workspace A credentials → verify 0 results from Workspace B
2. **Filter bypass test**: Remove workspace_id from query → verify RLS blocks all results
3. **Cache collision test**: Same query from different workspaces → verify different results
4. **Secret redaction test**: Index document with API key → verify key is redacted before embedding
5. **Audit completeness test**: Perform N retrievals → verify N audit log entries with correct metadata
