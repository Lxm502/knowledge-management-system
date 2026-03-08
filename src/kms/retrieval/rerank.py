"""Reranking stage for retrieval pipeline."""

from __future__ import annotations

from kms.models.base import BaseReranker
from kms.store.vector_store import SearchResult


class RerankStage:
    """Reranks search results using a cross-encoder or API reranker."""

    def __init__(self, reranker: BaseReranker, top_n: int = 7):
        self._reranker = reranker
        self._top_n = top_n

    def rerank(self, query: str, candidates: list[SearchResult]) -> list[SearchResult]:
        """Rerank candidates and return top_n results."""
        if not candidates:
            return []

        texts = [c.text for c in candidates]
        ranked = self._reranker.rerank(query, texts, self._top_n)

        return [
            SearchResult(
                chunk_id=candidates[r.index].chunk_id,
                text=candidates[r.index].text,
                score=r.score,
                parent_id=candidates[r.index].parent_id,
                metadata=candidates[r.index].metadata,
            )
            for r in ranked
        ]
