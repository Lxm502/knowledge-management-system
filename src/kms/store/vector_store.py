"""ChromaDB vector store wrapper for small chunks."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
import threading
from typing import TYPE_CHECKING, Callable

import chromadb

if TYPE_CHECKING:
    from kms.models.base import BaseEmbedding

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result from vector or hybrid search."""
    chunk_id: str
    text: str
    score: float
    parent_id: str
    metadata: dict


class ChromaVectorStore:
    """Thin wrapper around ChromaDB for small chunk storage and retrieval."""

    def __init__(self, path: str, collection_name: str, embedding_fn: BaseEmbedding):
        self._client = chromadb.PersistentClient(path=path)
        self._embedding_fn = embedding_fn
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        chunk_ids: list[str],
        texts: list[str],
        parent_ids: list[str],
        metadatas: list[dict] | None = None,
        *,
        embed_batch_size: int = 10,
        chroma_batch_size: int = 256,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        progress_callback: Callable[[int, int], None] | None = None,
        parallel_embeds: int = 2,
    ) -> None:
        """Add small chunks to ChromaDB with batched embedding and writes.
        
        Args:
            parallel_embeds: 并行嵌入请求数（默认 2，避免 API 限流）
        """
        if not chunk_ids:
            return
        if not (len(chunk_ids) == len(texts) == len(parent_ids)):
            raise ValueError("chunk_ids, texts, and parent_ids must have the same length.")
        if metadatas and len(metadatas) != len(chunk_ids):
            raise ValueError("metadatas must have the same length as chunk_ids.")
        if embed_batch_size <= 0 or chroma_batch_size <= 0:
            raise ValueError("embed_batch_size and chroma_batch_size must be positive integers.")
        if embed_batch_size > 10:
            raise ValueError("embed_batch_size 不能超过 10，API 最大支持 10")

        total = len(chunk_ids)
        logger.info(f"[VectorStore] 开始处理 {total} 个分块，嵌入批次大小={embed_batch_size}，并行数={parallel_embeds}")
        
        prepared_metas = []
        for i, pid in enumerate(parent_ids):
            meta = dict(metadatas[i]) if metadatas else {}
            meta["parent_id"] = pid
            prepared_metas.append(meta)

        # 线程安全的进度计数器
        progress_lock = threading.Lock()
        completed_count = 0
        started_count = 0  # 已开始处理的数量

        # 存储嵌入结果
        all_embeddings: dict[int, list[list[float]]] = {}
        
        # 创建批次列表
        batches = [(start, min(start + embed_batch_size, total)) 
                   for start in range(0, total, embed_batch_size)]
        
        # 定义带进度回调的嵌入函数
        def embed_batch_with_progress(start: int, end: int) -> list[list[float]]:
            """嵌入批次并在完成后更新进度"""
            nonlocal started_count, completed_count
            
            # 报告开始处理
            with progress_lock:
                started_count += (end - start)
                current_started = started_count
            
            # 报告开始进度
            if progress_callback:
                progress_callback(completed_count, total)
            
            batch_texts = texts[start:end]
            result = self._embed_with_retry(
                batch_texts=batch_texts,
                start=start,
                end=end,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
            )
            
            # 嵌入完成后立即更新进度
            with progress_lock:
                completed_count += (end - start)
                current = completed_count
            
            if progress_callback:
                progress_callback(current, total)
            
            return result
        
        # 并行处理嵌入
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        with ThreadPoolExecutor(max_workers=parallel_embeds) as executor:
            futures = {}
            for start, end in batches:
                future = executor.submit(embed_batch_with_progress, start, end)
                futures[future] = (start, end)
                logger.info(f"[VectorStore] 提交嵌入批次 [{start}:{end}]/{total}")
            
            # 收集结果
            for future in as_completed(futures):
                start, end = futures[future]
                try:
                    batch_embeddings = future.result()
                    all_embeddings[start] = batch_embeddings
                    logger.info(f"[VectorStore] 批次 [{start}:{end}] 嵌入完成")
                except Exception as e:
                    logger.error(f"[VectorStore] 批次 [{start}:{end}] 嵌入失败: {e}")
                    raise
        
        # 按顺序写入结果
        buffer_ids: list[str] = []
        buffer_docs: list[str] = []
        buffer_metas: list[dict] = []
        buffer_embeddings: list[list[float]] = []
        
        sorted_starts = sorted(all_embeddings.keys())
        for start in sorted_starts:
            end = min(start + embed_batch_size, total)
            batch_embeddings = all_embeddings[start]
            buffer_ids.extend(chunk_ids[start:end])
            buffer_docs.extend(texts[start:end])
            buffer_metas.extend(prepared_metas[start:end])
            buffer_embeddings.extend(batch_embeddings)

            while len(buffer_ids) >= chroma_batch_size:
                logger.info(f"[VectorStore] 正在写入 ChromaDB 批次 ({len(buffer_ids)} 个分块)...")
                self._collection.add(
                    ids=buffer_ids[:chroma_batch_size],
                    embeddings=buffer_embeddings[:chroma_batch_size],
                    documents=buffer_docs[:chroma_batch_size],
                    metadatas=buffer_metas[:chroma_batch_size],
                )
                del buffer_ids[:chroma_batch_size]
                del buffer_embeddings[:chroma_batch_size]
                del buffer_docs[:chroma_batch_size]
                del buffer_metas[:chroma_batch_size]

        if buffer_ids:
            logger.info(f"[VectorStore] 正在写入最后 {len(buffer_ids)} 个分块到 ChromaDB...")
            self._collection.add(
                ids=buffer_ids,
                embeddings=buffer_embeddings,
                documents=buffer_docs,
                metadatas=buffer_metas,
            )
        
        logger.info(f"[VectorStore] 处理完成: 共写入 {total} 个分块")

    def _embed_with_retry(
        self,
        *,
        batch_texts: list[str],
        start: int,
        end: int,
        max_retries: int,
        retry_backoff_seconds: float,
        timeout_seconds: float = 120.0,
    ) -> list[list[float]]:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
        
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"[VectorStore] 尝试嵌入批次 [{start}:{end}]，第 {attempt} 次...")
                
                # 使用线程池实现超时
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(self._embedding_fn.embed_texts, batch_texts)
                    try:
                        result = future.result(timeout=timeout_seconds)
                        logger.info(f"[VectorStore] 批次 [{start}:{end}] 嵌入成功")
                        return result
                    except FuturesTimeoutError:
                        future.cancel()
                        raise TimeoutError(f"嵌入操作超时 ({timeout_seconds}秒)")
                        
            except Exception as exc:
                last_error = exc
                logger.warning(f"[VectorStore] 嵌入批次 [{start}:{end}] 失败 (尝试 {attempt}/{max_retries}): {exc}")
                if attempt == max_retries:
                    break
                wait_time = retry_backoff_seconds * (2 ** (attempt - 1))
                logger.info(f"[VectorStore] 等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
        
        raise RuntimeError(
            f"嵌入批次 [{start}:{end}] 在 {max_retries} 次尝试后失败: {last_error}"
        ) from last_error

    def query(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        """Query ChromaDB by embedding similarity."""
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()) if self._collection.count() > 0 else 1,
            include=["documents", "metadatas", "distances"],
        )
        if not results["ids"][0]:
            return []

        search_results = []
        for i, chunk_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score: 1 - distance/2
            score = 1.0 - distance / 2.0
            parent_id = meta.pop("parent_id", "")
            
            # 调试日志
            if i == 0:
                logger.info(f"[VectorStore] 查询结果样本: chunk_id={chunk_id[:20]}..., parent_id={parent_id[:20] if parent_id else 'EMPTY'}..., meta_keys={list(meta.keys())}")
            
            search_results.append(SearchResult(
                chunk_id=chunk_id,
                text=results["documents"][0][i],
                score=score,
                parent_id=parent_id,
                metadata=meta,
            ))
        return search_results

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all chunks belonging to a document."""
        self._collection.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._collection.count()
    
    def diagnose(self) -> dict:
        """诊断 ChromaDB 数据状态"""
        count = self._collection.count()
        if count == 0:
            return {"count": 0, "has_parent_id": False, "sample": None}
        
        # 获取一些样本数据
        results = self._collection.peek(limit=5)
        
        has_parent_id = False
        sample = None
        if results["metadatas"]:
            for meta in results["metadatas"]:
                if "parent_id" in meta and meta["parent_id"]:
                    has_parent_id = True
                    break
            sample = {
                "chunk_id": results["ids"][0] if results["ids"] else None,
                "metadata_keys": list(results["metadatas"][0].keys()) if results["metadatas"] else [],
                "has_parent_id": "parent_id" in results["metadatas"][0] if results["metadatas"] else False,
            }
        
        return {
            "count": count,
            "has_parent_id": has_parent_id,
            "sample": sample,
        }
