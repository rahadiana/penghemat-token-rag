# Embeddings & Retrieval Patterns for Coding Agents

## Executive Summary

For coding-agent RAG, the best approach is **hybrid multi-path retrieval + AST-based chunking + cross-encoder reranking**. No single embedding model wins across all scenarios — selection depends on code domain, budget, and latency requirements.

---

## 1. Embedding Models: Selection Guide

### Production-Ready Options

| Model | Latency | Cost | Best For |
|-------|---------|------|----------|
| `text-embedding-3-small` | ~10ms | $0.02/1M tokens | General-purpose, quick iteration |
| `text-embedding-3-large` | ~25ms | $0.13/1M tokens | Code understanding, high accuracy |
| `code-embedding-ada-002` | ~15ms | $0.10/1M tokens | Legacy code search |
| `stella_en_400M_v5` | ~5ms | Free (local) | Local, zero-cost embedding |
| `gte-Qwen2-1.5B-instruct` | ~30ms | Free (local) | State-of-art hybrid (OOD + code) |
| `voyage-code-2` | ~15ms | $0.14/1M tokens | Best-in-class code retrieval |

### Recommendation Matrix

| Scenario | Recommended Model | Rationale |
|----------|------------------|-----------|
| **Low budget, low latency** | `stella_en_400M_v5` | Free, local, ~5ms |
| **Best accuracy** | `voyage-code-2` | Top MTEB code leaderboard (60.1) |
| **Long context (8K tokens)** | `voyage-code-2` | Supports 16K input context |
| **OOD generalization** | `gte-Qwen2-1.5B-instruct` | Strongest on unseen domains |
| **Hybrid code+natural language** | `text-embedding-3-large` | Balanced code and NL retrieval |

### Model Selection Heuristic

```
IF budget < $100/month AND latency < 10ms:
    → stella_en_400M_v5 (local)
ELSE IF accuracy > cost AND code-only domain:
    → voyage-code-2
ELSE IF 90% of queries are natural language:
    → text-embedding-3-small
ELSE:
    → text-embedding-3-large (balanced)
```

---

## 2. Chunking Strategy for Code/Diffs

### AST-Based Chunking (Recommended)

Using **tree-sitter** for AST-aware code chunking. Superior to naive line-count splitting because it respects syntactic boundaries.

```
CODE FILE
│
├─ AST Parse (tree-sitter)
│
├─ Identify semantic units:
│   ├─ Function definitions  (~50-200 lines each)
│   ├─ Class definitions     (~20-100 lines each)
│   ├─ Import blocks         (~5-20 lines)
│   └─ Top-level statements  (~variable)
│
└─ Create chunks with context window:
    ├─ Chunk body: semantic unit
    ├─ Prefix context: parent class/module name
    └─ Overlap: adjacent unit's summary
```

### CAST-Style Chunking Pipeline

Based on the CAST (Code AST) paper implementation:

```python
def chunk_code(source: str, language: str) -> list[Chunk]:
    tree = tree_sitter.parse(source, language)
    chunks = []
    
    for node in tree.root_node.children:
        if node.type in {"function_definition", "class_definition", 
                          "method_definition", "interface_declaration"}:
            # Main body
            body = source[node.start_byte:node.end_byte]
            
            # Context prefix: parent names
            parent = get_ancestor_name(node)
            context = f"File: {filepath}\nClass: {parent}\n"
            
            # Nested function signatures (not bodies)
            nested_sigs = extract_nested_signatures(node, source)
            
            chunks.append(Chunk(
                text=context + body,
                metadata={
                    "unit_type": node.type,
                    "name": get_node_name(node),
                    "parent": parent,
                    "nested_signatures": nested_sigs
                },
                start_line=node.start_point[0],
                end_line=node.end_point[0]
            ))
    
    return chunks
```

### Chunk Size Guidelines

| Content Type | Optimal Size | Overlap | Rationale |
|-------------|-------------|---------|-----------|
| Function body | 50-200 lines | 0 lines | Self-contained logic unit |
| Class definition | 20-100 lines | Method summaries | Class-level understanding |
| Diff (git) | Hunk-level | 0 lines | Each hunk = one change |
| Issue description | 256-512 tokens | 50 tokens | Semantic completeness |
| Comment | 1 comment = 1 chunk | N/A (thread-context) | Already dense information |

---

## 3. Retrieval Architecture: Hybrid Multi-Path

### Pipeline Design

```
QUERY
  │
  ├── PATH 1: BM25 Sparse Retrieval
  │   ├─ Inverted index on title + keywords
  │   └─ Recency-boosted scoring
  │
  ├── PATH 2: Dense Semantic Retrieval
  │   ├─ Query embedding → vector search
  │   ├─ Top-K (K=50) with cosine similarity
  │   └─ Metadata pre-filter (workspace_id, status)
  │
  └── PATH 3: Merging & Reranking
      ├─ Reciprocal Rank Fusion (RRF) for path 1+2 merge
      ├─ Cross-encoder reranking (BGE-reranker-v2-gemma)
      └─ Top-N (N=5) final results
```

### Fusion Strategy: Reciprocal Rank Fusion (RRF)

```python
def reciprocal_rank_fusion(results_list, k=60):
    """Merge multiple ranked result lists using RRF."""
    scores = {}
    for results in results_list:
        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
    
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

### Reranking

After fusion, apply cross-encoder for final precision:

| Reranker | NDCG@10 | Latency |
|----------|---------|---------|
| `BGE-reranker-v2-m3` | 0.672 | ~20ms |
| `BGE-reranker-v2-gemma` | 0.682 | ~40ms |
| `Cohere rerank-v3` | 0.689 | ~50ms (API) |
| `mxbai-rerank-base-v1` | 0.655 | ~15ms (local) |

**Recommendation**: `BGE-reranker-v2-m3` for balanced accuracy/latency.

---

## 4. Metadata Pre-Filtering

Filter BEFORE retrieval, not after — prevents top-K starvation:

```python
def search(query: str, workspace_id: str, filters: dict):
    # STEP 1: Build filter predicate
    predicate = f"workspace_id = '{workspace_id}'"
    if filters.get("status"):
        predicate += f" AND status IN ({filters['status']})"
    if filters.get("priority"):
        predicate += f" AND priority = '{filters['priority']}'"
    
    # STEP 2: Vector search WITH filter
    results = vector_store.similarity_search(
        query_embedding=embed(query),
        k=50,
        filter=predicate  # Applied DURING search, not after
    )
    
    # STEP 3: Rerank
    results = cross_encoder.rerank(query, results)[:5]
    
    return results
```

---

## 5. Caching Strategy

### Semantic Cache

```python
cache_key = f"{workspace_id}:{hashlib.md5(query.encode()).hexdigest()[:16]}"
cached = cache.get(cache_key)
if cached and (now() - cached.timestamp) < TTL:
    return cached.results
```

**TTL by content type**:
- Issue metadata: 1 hour
- Comments: TTL = min(1h, half-life decay)
- Todo status: 5 minutes

---

## 6. Current Research Limitations

| Gap | Impact | Mitigation |
|-----|--------|------------|
| **Incremental indexing** | Graph-based methods need re-index on code change | Staged re-indexing, diff-only updates |
| **Cross-language retrieval** | Retrieval across programming languages is weak | UniCoR framework, multi-language embeddings |
| **Context budget allocation** | How much of 8K/16K window for retrieval? | Adaptive budget: complexity-based allocation |
| **Agent-driven vs passive retrieval** | RL-based agents navigating repos vs vector search | Hybrid: passive for fast lookup, agent for deep exploration |

---

## 7. Concrete Implementation Priorities

**Phase 1** (immediate):
1. Set up tree-sitter for AST-based chunking (Python, TypeScript support first)
2. Integrate `text-embedding-3-small` for quick semantic retrieval
3. Implement RRF fusion + BGE-reranker-v2-m3

**Phase 2** (optimization):
1. Add metadata pre-filtering pipeline
2. Integrate semantic caching
3. Benchmark against baseline (full context vs RAG)

**Phase 3** (advanced):
1. Cross-language retrieval with UniCoR
2. Agent-driven navigation for deep explorations
3. Incremental re-indexing for live codebases
