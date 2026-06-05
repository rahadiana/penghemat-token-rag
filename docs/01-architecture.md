# RAG Architecture Integration Map for Multica/OpenCode

## Corpus Map — What Gets Retrieved

### 1. Issues (Primary Corpus Unit)

Each issue becomes one *document* in the vector store. Description is chunked with overlapping window. Title is used as sparse retrieval path (BM25) for exact keyword matching.

| Field | RAG Role | Retrieval Strategy |
|-------|----------|--------------------|
| `id` | Document ID | Exact match for session-tagged queries |
| `title` | Document title | Semantic search, sparse BM25 |
| `description` | Document body | Chunked 256-512 tokens, overlapping |
| `priority`/`status` | Metadata filters | Query-time scope: "all high-priority active issues" |
| `project_id`/`workspace_id` | Partition key | Retrieval boundary — only from same workspace |
| `parent_issue_id` | Hierarchical link | Always include parent context for sub-issues |

### 2. Comments (Contextual Threads)

Comments form threaded conversations. The structure:
- Each comment = 1 chunk (already dense, no re-splitting)
- Root comment + all replies = one logical document
- Threading provides built-in document structure
- Recency bias: newer comments → higher weight (exponential decay, half-life ~7 days)

| Field | RAG Role |
|-------|----------|
| `body` | Chunk text |
| `parent_thread_id` | Thread grouping |
| `created_at` | Temporal weight |
| `creator_type` | Source authority signal |

### 3. Metadata (Sparse Signal Layer)

KV metadata (pr_url, deploy_url, blocked_reason, decision) functions as **structured metadata filters** — NOT vector embedding targets. Index via relational DB with full-text index.

| Metadata Key | Retrieval Pattern |
|--------------|-------------------|
| `pr_url` / `pr_number` | Direct fetch when agent needs PR context |
| `blocked_reason` / `waiting_on` | Agent checks blocking status before acting |
| `decision` | Fact retrieval: "what was the architecture decision?" |

### 4. Todo Tracking (Task-Scoped Retrieval)

`todowrite` format: `[WHERE] [HOW] to [WHY] - expect [RESULT]`

| Field | Semantics | Retrieval Use |
|-------|-----------|---------------|
| WHERE | File/class path | Query-time filter: only todos relevant to current file |
| WHY | Intent | Semantic match: "why did we implement X?" |
| EXPECTED | Success criteria | Verification: compare actual vs expected result |

## Agent Query Patterns

### Pattern A: First-Contact Fetch
Agent newly assigned to issue → needs full context.

```
INPUT:  workspace_id, issue_id, agent_role
OUTPUT: (ranked by relevance)
  1. Issue title + description (full)           [weight: 1.0]
  2. Metadata entries (all)                     [weight: 1.0]
  3. Root comment + 2 most recent reply threads [weight: 0.8 + recency]
  4. Active todos (status != completed)         [weight: 0.7]
  5. Parent issue context (if sub-issue)        [weight: 0.6]
```

### Pattern B: Session Resume
Agent resumes with task_id → needs decision context and progress.

```
INPUT:  task_id, workspace_id
OUTPUT:
  1. Previous agent's last comments            [weight: 1.0]
  2. Completed todos                           [weight: 0.9]
  3. Metadata updates since last run           [weight: 0.8]
  4. New comments since last timestamp         [weight: 0.7]
```

### Pattern C: Cross-Reference
Agent needs context from related issues.

```
INPUT:  query_text, workspace_id, limit=5
OUTPUT: Top-K semantically similar issues/chunks
  Strategy: HIT tier → WARM tier → COLD tier cascade
```

## Integration Touchpoints

### Augmented `issue get`
RAG enriches issue JSON response with:
```json
{
  "issue": { "title": "...", "description": "...", ... },
  "rag_context": {
    "relevant_comments": [...],
    "similar_issues": [...],
    "todo_status": {...},
    "decision_log": [...]
  }
}
```

### Comment Relevance Scoring
Extend `comment list` with relevance ordering:
```
GET /issues/{id}/comments?relevance=high&max=10
```

### Session Embedding
On agent exit, embed the working state → enable fast resume for next run.

### Metadata as Function Call
Expose metadata KV as tools the agent can call:
```
get_metadata(key="pr_url") → "https://github.com/..."
get_metadata(key="decision") → "Use PostgreSQL + pgvector for RLS"
```

## Three-Tier Retrieval Cascade

| Tier | Mechanism | Token Cost | When to Use |
|------|-----------|------------|-------------|
| HIT | Metadata KV, parent tree, path match | 0 tokens | Deterministic lookups |
| WARM | BM25 sparse + text match | ~200 tokens | Keyword search, recency |
| COLD | Semantic embedding + reranking | ~1500 tokens | Cross-issue, intent matching |

## Security Boundary

- Retrieval is workspace/squad-scoped
- Query always includes workspace_id as partition filter
- RLS enforcement at database level
- Audit log: agent_id + workspace_id + chunk_ids per retrieval

## Migration Strategy

**Week 1-3**: Build structured metadata API (HIT tier)
**Week 3-6**: Add comment relevance scoring (WARM tier)
**Week 6-8**: Deploy vector store + semantic retrieval (COLD tier)

## Performance Targets

| Scenario | Before RAG | After RAG |
|----------|-----------|-----------|
| First-contact context load | 8000+ tokens (full thread) | ~1500 tokens (semantic top-K) |
| Session resume | 4000+ tokens (re-read) | ~500 tokens (metadata + decision log) |
| Cross-issue search | Manual scan, 20k+ tokens | ~1500 tokens (semantic top-3) |
| PR status verification | Full comment scan | ~50 tokens (metadata HIT) |

## Summary

RAG for Multica/OpenCode is a **three-tier retrieval cascade**:
1. **HIT tier** — deterministic, 0 token — metadata KV, parent/child tree, path-based todo match
2. **WARM tier** — BM25 sparse, ~200 token — issue title, comment recency, todo text match
3. **COLD tier** — semantic embedding, ~1500 token — cross-issue search, similar session, intent matching

Integration surfaces: `issue get` augmentation, `comment list` relevance scoring, session state embedding, metadata-as-function-call.
