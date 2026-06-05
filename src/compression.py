"""
Compression layer for Token Efficiency.
Implements UltraGist-style extraction, summarization, and token measurement.
"""

import logging
from typing import TypedDict

logger = logging.getLogger(__name__)


class TokenMetrics(TypedDict):
    baseline_tokens: int
    rag_tokens: int
    savings_ratio: float
    cache_hit_rate: float
    compression_ratio: float


class TokenTracker:
    """Track token usage across the RAG pipeline."""

    def __init__(self):
        self.baseline_tokens = 0     # If full context used
        self.rag_tokens = 0          # With RAG (retrieved + prompt)
        self.cache_hits = 0
        self.cache_misses = 0
        self.raw_context_tokens = 0  # Pre-compression
        self.compressed_tokens = 0   # Post-compression

    def measure_baseline(self, prompt_tokens: int):
        self.baseline_tokens += prompt_tokens

    def measure_rag(self, retrieved_tokens: int, prompt_tokens: int):
        self.rag_tokens += (retrieved_tokens + prompt_tokens)

    def measure_compression(self, raw_tokens: int, compressed_tokens: int):
        self.raw_context_tokens += raw_tokens
        self.compressed_tokens += compressed_tokens

    def record_cache_hit(self):
        self.cache_hits += 1

    def record_cache_miss(self):
        self.cache_misses += 1

    @property
    def savings_ratio(self) -> float:
        if self.baseline_tokens == 0:
            return 0.0
        return 1.0 - (self.rag_tokens / self.baseline_tokens)

    @property
    def hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0

    @property
    def compression_ratio(self) -> float:
        if self.raw_context_tokens == 0:
            return 0.0
        return 1.0 - (self.compressed_tokens / self.raw_context_tokens)

    def summary(self) -> TokenMetrics:
        return {
            "baseline_tokens": self.baseline_tokens,
            "rag_tokens": self.rag_tokens,
            "savings_ratio": self.savings_ratio,
            "cache_hit_rate": self.hit_rate,
            "compression_ratio": self.compression_ratio,
        }


class CompressionLayer:
    """Token efficiency layer for retrieved context."""

    COMPRESSION_RULES = {
        "issue": {
            "age_hours": 168,  # 7 days
            "strategy": "extractive",
            "ratio": 0.5
        },
        "comment": {
            "age_hours": 72,   # 3 days
            "strategy": "summarization",
            "ratio": 0.3
        },
        "todo": {
            "age_hours": 24,   # 1 day
            "strategy": "keep_raw",
            "ratio": 1.0
        },
    }

    def __init__(self, tracker: TokenTracker = None):
        self.tracker = tracker or TokenTracker()

    def compress(self, content: str, content_type: str,
                 age_hours: float, target_ratio: float = None) -> str:
        """Compress content based on type, age, and strategy rules."""
        raw_tokens = self._estimate_tokens(content)

        rule = self.COMPRESSION_RULES.get(content_type, {
            "age_hours": float('inf'),
            "strategy": "keep_raw",
            "ratio": 1.0
        })

        # Fresh data is kept raw
        if age_hours <= rule["age_hours"]:
            self.tracker.measure_compression(raw_tokens, raw_tokens)
            return content

        ratio = target_ratio or rule["ratio"]
        strategy = rule["strategy"]

        if strategy == "keep_raw" or ratio >= 1.0:
            result = content
        elif strategy == "extractive":
            result = self._extractive_compress(content, ratio)
        elif strategy == "summarization":
            result = self._summarize(content, ratio)
        else:
            result = content

        compressed_tokens = self._estimate_tokens(result)
        self.tracker.measure_compression(raw_tokens, compressed_tokens)

        return result

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 characters)."""
        return max(1, len(text) // 4)

    def _extractive_compress(self, text: str, ratio: float) -> str:
        """LLMLingua-style extractive compression. Keeps key sentences."""
        sentences = [s.strip() for s in text.replace('\n', '. ').split('.') if s.strip()]
        if not sentences:
            return text

        keep_count = max(1, int(len(sentences) * ratio))

        # Heuristic: keep first and last sentence (intro/conclusion), then pick longest
        to_keep = [0]
        if len(sentences) > 1:
            to_keep.append(len(sentences) - 1)

        remaining = [(i, len(s)) for i, s in enumerate(sentences) if i not in to_keep]
        remaining.sort(key=lambda x: x[1], reverse=True)

        for i, _ in remaining[:keep_count - len(to_keep)]:
            to_keep.append(i)

        to_keep.sort()
        return ". ".join(sentences[i] for i in to_keep) + "."

    def _summarize(self, text: str, ratio: float) -> str:
        """Gist-style summarization (mock)."""
        # In production, use a cheap LLM call (e.g., GPT-4o-mini)
        tokens = text.split()
        target_len = max(10, int(len(tokens) * ratio))

        if target_len >= len(tokens):
            return text

        return "[SUMMARY] " + " ".join(tokens[:target_len]) + "..."


class IntentRouter:
    """Route queries to right model based on complexity to save tokens."""

    def classify(self, query: str) -> str:
        query = query.lower()

        simple_triggers = ["what is", "where is", "show me", "status of"]
        if any(t in query for t in simple_triggers) and len(query.split()) < 10:
            return "simple"

        complex_triggers = ["why", "how", "debug", "architect", "compare"]
        if any(t in query for t in complex_triggers):
            return "complex"

        return "moderate"

    def get_routing_params(self, complexity: str) -> dict:
        if complexity == "simple":
            return {"model": "gpt-4o-mini", "top_k": 2}
        elif complexity == "moderate":
            return {"model": "gpt-4o-mini", "top_k": 5}
        else:
            return {"model": "gpt-4o", "top_k": 10}
