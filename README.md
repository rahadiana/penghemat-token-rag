# Penghemat Token - RAG System

Token-efficient context management system for Multica/OpenCode agents using Retrieval-Augmented Generation (RAG).

## Overview

This system addresses the core problem: **token usage increases drastically as context grows large** in Multica agent sessions. The RAG system maintains token efficiency without losing context quality.

### Key Innovations

| Feature | Traditional Approach | This System |
|---------|---------------------|-------------|
| Context Retention | Full context in prompt | Stratified retention |
| Retrieval | Full-text search only | Hybrid multi-path (semantic + BM25 + metadata) |
| Token Savings | N/A | 60-80% reduction via compression |
| Security | Post-retrieval filtering | In-database isolation (RLS) |

## Architecture

### Three-Tier Retrieval Cascade

```
┌─────────────────────────────────────────────────────────────┐
│                        HIT Tier (0 tokens)                   │
│  • Metadata KV lookup (pr_url, deploy_url, decision)        │
│  • Parent/child tree traversal                               │
│  • Path-based todo matching                                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                        WARM Tier (~200 tokens)               │
│  • BM25 sparse retrieval                                     │
│  • Issue title, comment recency, todo text match             │
│  • Pre-filtered by workspace/squad                           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                        COLD Tier (~1500 tokens)              │
│  • Semantic embedding retrieval                              │
│  • Cross-issue search, similar sessions                      │
│  • Intent matching with reranking                            │
└─────────────────────────────────────────────────────────────┘
```

### Corpus Structure

- **Issues** → Primary document units (description chunked, title sparse index)
- **Comments** → Context threads (thread grouping, recency weighting)
- **Metadata** → Structured filters (not embedded, full-text indexed)
- **Todos** → Task-scoped retrieval (WHERE/WHY/EXPECTED fields)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run local demo
python -m examples.multica_integration

# Run tests
pytest tests/ -v
```

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/01-architecture.md) | Integration map for Multica workflow |
| [Embeddings & Retrieval](docs/02-embeddings-retrieval.md) | Multi-path retrieval patterns |
| [Token Efficiency](docs/03-token-efficiency.md) | Compression strategies & metrics |
| [Security](docs/04-security-permissions.md) | Threat model & controls checklist |

## Token Efficiency Framework

| Strategy | Expected Savings | Latency Impact |
|----------|-----------------|----------------|
| Semantic Caching | ~40% | Negligible |
| Intent Routing (mini→heavy) | ~50% | Variable |
| Prompt Caching | 90% (input) | Instant |
| Adaptive Retrieval Depth | 30-60% | Reduced k |

**Formula**: `Total Tokens = (1 - Σ savings_i) × Base Tokens`

## Security Model

- **Workspace Isolation**: DB-level RLS enforcement
- **Secret Filtering**: Pre-embedding redaction (API keys, PII)
- **Audit Trail**: Immutable retrieval logs
- **Anomaly Detection**: Cross-workspace query alerts

## Integration with Multica

```python
from src.retriever import RAGRetriever
from src.compression import CompressionLayer

# Initialize with workspace context
retriever = RAGRetriever(workspace_id="your-workspace-id")

# Get context for current issue
context = retriever.get_context(
    issue_id="issue-123",
    max_tokens=2000
)

# Compress retrieved text if needed
compressor = CompressionLayer()
compressed = compressor.compress(
    content="\n".join(r.document.content for r in context.results),
    content_type="issue",
    age_hours=200,
    target_ratio=0.5,
)
```

## Requirements

- Python 3.10+
- PostgreSQL 15+ with pgvector
- OpenAI API or open-source embedding model
- tree-sitter for AST-based code chunking

## License

MIT
