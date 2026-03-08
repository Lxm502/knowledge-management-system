"""Hybrid retrieval combining dense and sparse search with Reciprocal Rank Fusion."""

from __future__ import annotations

import logging

from kms.store.bm25_index import BM25Index
from kms.store.vector_store import ChromaVectorStore, SearchResult

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines dense (vector) and sparse (BM25) retrieval using RRF."""

    def __init__(
        self,
        dense: ChromaVectorStore,
        sparse: BM25Index,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        rrf_k: int = 60,
    ):
        self._dense = dense
        self._sparse = sparse
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._rrf_k = rrf_k

    def search(self, query: str, query_embedding: list[float]) -> list[SearchResult]:
        """Perform hybrid search and return RRF-fused results."""
        # Dense retrieval
        dense_results = self._dense.query(query_embedding, self._dense_top_k)
        logger.info(f"[HybridRetriever] Dense 搜索返回 {len(dense_results)} 个结果")
        
        # 检查 dense 结果中的 parent_id
        if dense_results:
            sample = dense_results[0]
            logger.info(f"[HybridRetriever] Dense 样本: chunk_id={sample.chunk_id[:20]}..., parent_id={sample.parent_id[:20] if sample.parent_id else 'EMPTY'}...")

        # Sparse retrieval
        sparse_raw = self._sparse.search(query, self._sparse_top_k)

        # Build SearchResult list for sparse results
        # We need parent_id from dense results or metadata; for BM25, we store chunk_id -> text
        # Build a lookup from dense results for parent_id
        dense_lookup = {r.chunk_id: r for r in dense_results}

        sparse_results = []
        for chunk_id, text, score in sparse_raw:
            if chunk_id in dense_lookup:
                parent_id = dense_lookup[chunk_id].parent_id
                metadata = dense_lookup[chunk_id].metadata
            else:
                parent_id = ""  # Will be resolved later if needed
                metadata = {}
            sparse_results.append(SearchResult(
                chunk_id=chunk_id,
                text=text,
                score=score,
                parent_id=parent_id,
                metadata=metadata,
            ))

        fused = reciprocal_rank_fusion(
            dense_results, sparse_results, k=self._rrf_k,
        )
        
        # 检查融合后的结果
        if fused:
            sample = fused[0]
            logger.info(f"[HybridRetriever] RRF 融合后样本: chunk_id={sample.chunk_id[:20]}..., parent_id={sample.parent_id[:20] if sample.parent_id else 'EMPTY'}...")
        
        return fused


def reciprocal_rank_fusion(
    *result_lists: list[SearchResult], k: int = 60,
) -> list[SearchResult]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    RRF score for document d = sum over all lists: 1 / (k + rank(d))
    where rank is 1-indexed position in each list.
    """
    # Track RRF scores and best SearchResult for each chunk_id
    rrf_scores: dict[str, float] = {}
    best_result: dict[str, SearchResult] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            cid = result.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            # Keep the result with more metadata
            if cid not in best_result or (result.parent_id and not best_result[cid].parent_id):
                best_result[cid] = result

    # Sort by RRF score descending
    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    return [
        SearchResult(
            chunk_id=cid,
            text=best_result[cid].text,
            score=rrf_scores[cid],
            parent_id=best_result[cid].parent_id,
            metadata=best_result[cid].metadata,
        )
        for cid in sorted_ids
    ]
