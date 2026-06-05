# Contributing Guide

This repository is intended as a foundation for multiple future applications that need token-efficient, workspace-safe RAG.

## Development Principles

1. **Filter before retrieval**
   - Never retrieve globally and filter afterward.
   - Workspace and permission filters must be applied before ranking.

2. **Measure token savings**
   - Every retrieval/compression change should preserve or improve `TokenTracker` metrics.
   - Prefer fewer, higher-quality chunks over broad retrieval.

3. **Keep Markdown actionable**
   - Architecture docs should explain decisions, trade-offs, and implementation steps.
   - Avoid generic RAG theory unless it changes an implementation choice.

4. **Security tests are mandatory**
   - Any change to retrieval, cache, or permissions must include/update an E2E test.
   - Cross-workspace leakage tests must stay green.

## Local Workflow

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
```

## Required Test Coverage

Before merging changes, validate:

- Retrieval pipeline returns relevant documents.
- Token budget is enforced.
- Compression saves tokens while preserving key context.
- Workspace isolation prevents cross-tenant leakage.
- Cache keys include workspace identity.
- Secret redaction happens before embedding.
- Audit logs record every retrieval event.

## Roadmap for Productionization

1. Replace `MockEmbeddingModel` with `text-embedding-3-large`, `voyage-code-2`, or local `stella_en_400M_v5`.
2. Replace `InMemoryVectorStore` with PostgreSQL + pgvector + Row-Level Security.
3. Add tree-sitter AST chunking for Python and TypeScript.
4. Add real cross-encoder reranking (`BGE-reranker-v2-m3`).
5. Integrate with Multica `issue get`, `comment list`, and metadata APIs.
