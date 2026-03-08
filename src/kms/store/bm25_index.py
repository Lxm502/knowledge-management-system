"""BM25 sparse search index with persistence."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Tokenizer for BM25 that supports Chinese and English.
    
    对于中文：按字符分割（简单但有效）
    对于英文：按单词分割
    """
    if not text:
        return []
    
    tokens = []
    
    # 分离中文和非中文部分
    # 中文字符范围：\u4e00-\u9fff
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
    non_chinese_pattern = re.compile(r'[^\u4e00-\u9fff]+')
    
    # 提取中文部分，按字符分割
    for match in chinese_pattern.finditer(text):
        chinese_text = match.group()
        tokens.extend(list(chinese_text))
    
    # 提取非中文部分，按单词分割
    for match in non_chinese_pattern.finditer(text):
        non_chinese_text = match.group()
        words = re.findall(r'\w+', non_chinese_text.lower())
        tokens.extend(words)
    
    return tokens


class BM25Index:
    """BM25 index for sparse retrieval over small chunks."""

    def __init__(self, index_path: str):
        self._index_path = Path(index_path)
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._chunk_ids: list[str] = []
        self._corpus: list[list[str]] = []  # tokenized texts
        self._texts: list[str] = []  # raw texts for returning
        self._bm25: BM25Okapi | None = None

    def add_documents(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Add documents to the index. Call rebuild() after all additions."""
        for cid, text in zip(chunk_ids, texts):
            self._chunk_ids.append(cid)
            self._texts.append(text)
            self._corpus.append(_tokenize(text))

    def rebuild(self) -> None:
        """Rebuild BM25 model from current corpus."""
        if self._corpus:
            self._bm25 = BM25Okapi(self._corpus)
        else:
            self._bm25 = None

    def search(self, query: str, top_k: int) -> list[tuple[str, str, float]]:
        """Search the index. Returns list of (chunk_id, text, score)."""
        if not self._bm25 or not self._corpus:
            logger.warning(f"[BM25] 索引为空，无法搜索")
            return []

        tokenized_query = _tokenize(query)
        logger.info(f"[BM25] 查询: '{query}', 分词结果: {tokenized_query[:20]}...")
        
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        indexed_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        results = [
            (self._chunk_ids[idx], self._texts[idx], float(score))
            for idx, score in indexed_scores
            if score > 0
        ]
        
        logger.info(f"[BM25] 搜索完成，返回 {len(results)} 个结果，最高分数: {results[0][2]:.4f}" if results else "[BM25] 搜索完成，无结果")
        
        return results

    def remove_by_chunk_ids(self, ids_to_remove: set[str]) -> None:
        """Remove chunks by ID. Call rebuild() afterwards."""
        filtered = [
            (cid, text, tokens)
            for cid, text, tokens in zip(self._chunk_ids, self._texts, self._corpus)
            if cid not in ids_to_remove
        ]
        if filtered:
            self._chunk_ids, self._texts, self._corpus = zip(*filtered)
            self._chunk_ids = list(self._chunk_ids)
            self._texts = list(self._texts)
            self._corpus = list(self._corpus)
        else:
            self._chunk_ids = []
            self._texts = []
            self._corpus = []

    def save(self) -> None:
        """Persist index to disk."""
        data = {
            "chunk_ids": self._chunk_ids,
            "texts": self._texts,
            "corpus": self._corpus,
        }
        with open(self._index_path, "wb") as f:
            pickle.dump(data, f)

    def load(self) -> None:
        """Load index from disk."""
        if not self._index_path.exists():
            return
        with open(self._index_path, "rb") as f:
            data = pickle.load(f)
        self._chunk_ids = data["chunk_ids"]
        self._texts = data["texts"]
        self._corpus = data["corpus"]
        self.rebuild()

    @property
    def size(self) -> int:
        return len(self._chunk_ids)
