"""End-to-end query engine: search -> rerank -> parent expand -> LLM generate."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from kms.config import KMSConfig
from kms.models.base import BaseEmbedding, BaseLLM
from kms.query.prompts import CONTEXT_TEMPLATE, QUERY_PROMPT, SYSTEM_PROMPT
from kms.retrieval.hybrid import HybridRetriever
from kms.retrieval.rerank import RerankStage
from kms.store.doc_store import DocStore, ParentChunk

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Result of a query against the knowledge base."""
    answer: str
    sources: list[ParentChunk] = field(default_factory=list)


class QueryEngine:
    """Orchestrates the full RAG query pipeline."""

    def __init__(
        self,
        config: KMSConfig,
        llm: BaseLLM,
        embedding: BaseEmbedding,
        retriever: HybridRetriever,
        reranker: RerankStage,
        doc_store: DocStore,
    ):
        self._config = config
        self._llm = llm
        self._embedding = embedding
        self._retriever = retriever
        self._reranker = reranker
        self._doc_store = doc_store

    def query(self, question: str) -> QueryResult:
        """Execute a full RAG query pipeline.

        1. Embed the question
        2. Hybrid search (dense + sparse + RRF)
        3. Rerank candidates
        4. Expand to parent chunks (Small-to-Big)
        5. Generate answer with LLM
        """
        logger.info(f"[QueryEngine] 处理问题: {question}")
        
        # 1. Embed query
        query_vec = self._embedding.embed_query(question)
        logger.info(f"[QueryEngine] 查询向量生成完成，维度: {len(query_vec)}")

        # 2. Hybrid search
        candidates = self._retriever.search(question, query_vec)
        logger.info(f"[QueryEngine] 混合搜索完成，找到 {len(candidates)} 个候选")

        if not candidates:
            logger.warning("[QueryEngine] 没有找到任何候选结果")
            return QueryResult(answer="抱歉，知识库中没有找到与您问题相关的信息。请尝试使用不同的关键词或更具体的问题。")

        # 3. Rerank
        reranked = self._reranker.rerank(question, candidates)
        logger.info(f"[QueryEngine] 重排序完成，保留 {len(reranked)} 个结果")
        
        # 检查重排序后的最高分数
        if reranked:
            top_score = reranked[0].score
            logger.info(f"[QueryEngine] 最高相关性分数: {top_score:.4f}")

        if not reranked:
            logger.warning("[QueryEngine] 重排序后没有结果")
            return QueryResult(answer="抱歉，知识库中没有找到与您问题相关的信息。请尝试使用不同的关键词或更具体的问题。")

        # 4. Parent expansion: map small chunks -> parent chunks, deduplicate
        parent_ids = list(dict.fromkeys(
            r.parent_id for r in reranked if r.parent_id
        ))
        max_parents = self._config.retrieval.max_parent_chunks
        
        logger.info(f"[QueryEngine] 提取的 parent_ids: {parent_ids[:5]}... (共 {len(parent_ids)} 个)")
        
        parent_chunks = self._doc_store.get_parent_chunks(parent_ids[:max_parents])
        logger.info(f"[QueryEngine] 父分块扩展完成，找到 {len(parent_chunks)} 个父分块")

        if not parent_chunks:
            # Fallback: use the reranked small chunks directly
            logger.warning("[QueryEngine] 没有找到父分块，使用小分块作为上下文")
            context = "\n\n---\n\n".join(r.text for r in reranked[:max_parents])
        else:
            # 5. Build context from parent chunks
            context = "\n\n".join(
                CONTEXT_TEMPLATE.format(
                    source=pc.section_title or pc.metadata.get("filename", "unknown"),
                    text=pc.text,
                )
                for pc in parent_chunks
            )
        
        logger.info(f"[QueryEngine] 上下文长度: {len(context)} 字符")

        # 6. Call LLM
        prompt = QUERY_PROMPT.format(context=context, question=question)
        answer = self._llm.generate(prompt=prompt, system=SYSTEM_PROMPT)

        return QueryResult(answer=answer, sources=parent_chunks)
