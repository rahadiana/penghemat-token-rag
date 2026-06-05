# Token Efficiency & Compression Strategies

## The Problem

In RAG-enhanced agent systems, token overhead comes from:
1. **Over-retrieval**: Retrieving more context than the query needs (top-10 when top-3 suffices)
2. **Redundant retrieval**: Same query → same results (no cache)
3. **Model mismatch**: Heavy model (GPT-4) for simple classification queries
4. **Uncompressed repetition**: Duplicate information across chunks

---

## 1. Token Measurement Framework

### Core Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| **Token Savings Ratio** | `1 - (tokens_rag / tokens_baseline)` | > 0.5 |
| **Retrieval Precision** | `relevant_chunks / retrieved_chunks` | > 0.8 |
| **Hit Rate** | `queries_cached / total_queries` | > 0.3 |
| **Compression Ratio** | `1 - (compressed_tokens / raw_tokens)` | > 0.6 |
| **Cost Efficiency** | `answer_quality / token_cost` | Maximize |
| **Latency Budget** | `retrieval_latency + reranking_latency` | < 200ms |

### Measurement Harness

```python
class TokenEfficiencyMetrics:
    """Track token usage before/after RAG integration."""
    
    def __init__(self):
        self.baseline_tokens = 0     # Without RAG
        self.rag_tokens = 0          # With RAG
        self.cache_hits = 0
        self.cache_misses = 0
        self.compression_events = 0
        self.total_compression_savings = 0
    
    def measure_baseline(self, prompt_tokens: int):
        self.baseline_tokens += prompt_tokens
    
    def measure_rag(self, retrieved_tokens: int, prompt_tokens: int):
        self.rag_tokens += (retrieved_tokens + prompt_tokens)
    
    @property
    def savings_ratio(self) -> float:
        if self.baseline_tokens == 0:
            return 0.0
        return 1 - (self.rag_tokens / self.baseline_tokens)
    
    @property
    def hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0
    
    def summary(self) -> dict:
        return {
            "baseline_tokens": self.baseline_tokens,
            "rag_tokens": self.rag_tokens,
            "savings_ratio": f"{self.savings_ratio:.1%}",
            "cache_hit_rate": f"{self.hit_rate:.1%}",
            "compression_savings": self.total_compression_savings,
            "end_to_end_efficiency": (
                self.baseline_tokens / self.rag_tokens 
                if self.rag_tokens > 0 else float('inf')
            )
        }
```

---

## 2. Compression Strategies

### Strategy Comparison

| Strategy | Mechanism | Savings | Fidelity Risk | Latency |
|----------|-----------|---------|---------------|---------|
| **Semantic Caching** | Exact/matched query cache hit | ~40% | None | +5ms |
| **Intent Routing** | Light model → heavy model escalation | ~50% | Low (correct routing) | +30ms |
| **Prompt Caching** | HTTP cache headers (Anthropic/OpenAI) | 90% (input tokens) | None | 0ms |
| **Adaptive Depth** | Dynamic K based on complexity | 30-60% | Moderate | -50ms (fewer chunks) |
| **UltraGist** | Compression prior to RAG | 50-70% | Moderate | +100ms |
| **LLMLingua-2** | Extractive compression | 60-80% | Low-Medium | +80ms |
| **Gist Token** | Vector-level summarization | 40-60% | Medium | +50ms |

### UltraGist Pattern

Inspired by UltraGist paper — compress documents BEFORE embedding:

```
RAW DOCUMENT (10K tokens)
    │
    ├─ Extractive compression (LLMLingua-2)
    │   └─ Keeps key sentences, drops redundant examples
    │   └─ Output: ~3K tokens
    │
    ├─ Embed compressed document
    │
    └─ On retrieval: expand with summarization
        └─ Fidelity check: compare compressed vs raw embedding cosine sim
        └─ If similarity < 0.85: flag for re-compression
```

### Hybrid Compression Pipeline

```python
class CompressionPipeline:
    """Selective compression based on content type and age."""
    
    COMPRESSION_RULES = {
        "issue_description": {
            "age_hours": 168,  # 7 days
            "strategy": "extractive",
            "ratio": 0.5
        },
        "comments": {
            "age_hours": 72,   # 3 days
            "strategy": "summarization",
            "ratio": 0.3
        },
        "code_diff": {
            "age_hours": 24,   # 1 day
            "strategy": "keep_raw",  # Code diffs degrade fast
            "ratio": 1.0
        },
        "metadata": {
            "age_hours": float('inf'),  # Never compress metadata
            "strategy": "keep_raw",
            "ratio": 1.0
        }
    }
    
    def compress(self, content: str, content_type: str, 
                 age_hours: float) -> tuple[str, float]:
        rule = self.COMPRESSION_RULES[content_type]
        
        if age_hours <= rule["age_hours"]:
            return content, 1.0  # Too fresh, keep raw
        
        if rule["strategy"] == "keep_raw":
            return content, 1.0
        
        if rule["strategy"] == "extractive":
            return self.extractive_compress(content, rule["ratio"])
        
        if rule["strategy"] == "summarization":
            return self.summarize(content, rule["ratio"])
        
        return content, 1.0
```

---

## 3. The "Lean RAG" Loop

A four-step efficiency cycle running per-query:

```
┌─────────────────────────────────────────────────┐
│            THE LEAN RAG LOOP                     │
│                                                  │
│  1. SEMANTIC CACHING (~40% savings)              │
│     └─ Filter: query seen before?                │
│        └─ YES → return cached answer             │
│        └─ NO  → continue                         │
│                                                  │
│  2. INTENT ROUTING (~50% savings)                │
│     └─ Classify query complexity                 │
│        └─ SIMPLE → GPT-4o-mini + small context   │
│        └─ COMPLEX → GPT-4o + full retrieval      │
│                                                  │
│  3. PROMPT CACHING (90% input discount)          │
│     └─ Static prompt parts → cache_control       │
│     └─ Dynamic parts only → full cost             │
│                                                  │
│  4. ADAPTIVE RETRIEVAL DEPTH (30-60% savings)    │
│     └─ Router decides K based on complexity:     │
│        └─ K=2 for simple queries                 │
│        └─ K=5 for moderate queries               │
│        └─ K=10 for complex queries               │
└─────────────────────────────────────────────────┘
```

### Implementation

```python
class LeanRAGLoop:
    def __init__(self):
        self.cache = SemanticCache()
        self.router = IntentRouter()
        self.retriever = AdaptiveRetriever()
        self.metrics = TokenEfficiencyMetrics()
    
    async def process(self, query: str, workspace_id: str) -> RAGResult:
        # Step 1: Cache check
        cached = await self.cache.lookup(query, workspace_id)
        if cached:
            self.metrics.cache_hits += 1
            return cached
        
        self.metrics.cache_misses += 1
        
        # Step 2: Intent routing
        complexity = self.router.classify(query)
        
        if complexity == "simple":
            # Light model + small context
            k = 2
            model = "gpt-4o-mini"
        elif complexity == "moderate":
            k = 5
            model = "gpt-4o-mini"
        else:
            k = 10
            model = "gpt-4o"
        
        # Step 3: Adaptive retrieval
        context = await self.retriever.search(
            query=query,
            k=k,
            workspace_id=workspace_id
        )
        
        # Step 4: Generate (with prompt caching)
        result = await self.generate(query, context, model)
        
        # Cache result
        await self.cache.store(query, workspace_id, result)
        
        return result
```

---

## 4. Freshness vs Compression Trade-off

### Principle

> **"Fresh data is raw, context data is compressed"**

| Content Age | Strategy | Rationale |
|-------------|----------|-----------|
| < 1 hour | Raw (keep original) | Maximum accuracy for active work |
| 1-24 hours | Raw + metadata | Still active, minimal degradation risk |
| 1-7 days | Extractive compression | Keep key facts, drop fluff |
| > 7 days | Summarization (Gist) | Background knowledge, high compression |
| > 30 days | Archive summary | One-line contextual markers |

### Decay Function

```python
def get_compression_ratio(age_hours: float) -> float:
    """Sigmoid-based compression ratio."""
    if age_hours < 1:
        return 0.0  # No compression
    elif age_hours < 24:
        return 0.2  # Minimal
    elif age_hours < 168:  # 7 days
        return 0.5  # Moderate
    elif age_hours < 720:  # 30 days
        return 0.7  # Aggressive
    else:
        return 0.9  # Near-complete compression
```

---

## 5. Industry Cost Benchmarks

### Token Pricing (May 2026)

| Model | Input $/1M tokens | Output $/1M tokens | Cached Input |
|-------|-------------------|---------------------|--------------|
| GPT-4o | $2.50 | $10.00 | $1.25 |
| GPT-4o-mini | $0.15 | $0.60 | $0.075 |
| Claude 3.5 Sonnet | $3.00 | $15.00 | $0.30 |
| Claude 3 Haiku | $0.25 | $1.25 | $0.03 |

### Cost Impact of RAG Strategies

| Strategy | Monthly Cost (No RAG) | Monthly Cost (With RAG) | Savings |
|----------|----------------------|------------------------|---------|
| Semantic Caching | $500 | $300 | 40% |
| + Intent Routing | $500 | $150 | 70% |
| + Prompt Caching | $500 | $100 | 80% |
| + All Strategies | $500 | $75 | 85% |

---

## 6. Compression Quality Gates

Every compression MUST pass quality checks:

```python
class CompressionGate:
    MIN_SIMILARITY = 0.85      # Cosine similarity threshold
    MAX_DELTA = 0.15           # Max acceptable quality drop
    
    def validate(self, original: str, compressed: str) -> bool:
        original_emb = embed(original)
        compressed_emb = embed(compressed)
        
        similarity = cosine_similarity(original_emb, compressed_emb)
        
        if similarity < self.MIN_SIMILARITY:
            logger.warning(
                f"Compression degraded below threshold: {similarity:.3f} < {self.MIN_SIMILARITY}"
            )
            return False
        
        return True
    
    def compare_retrieval(self, original: str, compressed: str, 
                          queries: list[str]) -> dict:
        """Test retrieval accuracy on both versions."""
        original_results = [retrieve(q, [original]) for q in queries]
        compressed_results = [retrieve(q, [compressed]) for q in queries]
        
        hits = sum(
            1 for o, c in zip(original_results, compressed_results)
            if self._matches(o, c)
        )
        
        return {
            "retrieval_hit_rate": hits / len(queries),
            "degradation": 1 - (hits / len(queries))
        }
```

---

## Summary

The token efficiency framework operates on four principles:
1. **Cache aggressively** — 40% savings from semantic caching alone
2. **Route intelligently** — light models for simple queries, heavy for complex
3. **Compress adaptively** — freshness-aware compression ratios
4. **Measure continuously** — token metrics drive optimization decisions
