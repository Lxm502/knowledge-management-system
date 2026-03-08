"""Hierarchical chunker for Small-to-Big retrieval strategy.

Two-pass chunking:
1. Split document into parent chunks (~1500 tokens) respecting structure boundaries
2. Sub-split each parent into small chunks (~256 tokens) for vector indexing
Each small chunk stores its parent_id for context expansion at query time.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

logger = logging.getLogger(__name__)


@dataclass
class SmallChunk:
    """A small chunk for vector indexing."""

    chunk_id: str
    text: str
    parent_id: str
    doc_id: str
    position: int
    metadata: dict = field(default_factory=dict)


@dataclass
class ParentChunkData:
    """Parent chunk data for context store."""

    parent_id: str
    text: str
    doc_id: str
    section_title: str | None = None
    metadata: dict = field(default_factory=dict)


def _make_id(doc_id: str, text: str, suffix: str) -> str:
    """Generate a stable ID for a chunk based on doc_id and text hash."""
    h = hashlib.sha256(f"{doc_id}:{text}".encode()).hexdigest()[:16]
    return f"{h}-{suffix}"


class HierarchicalChunker:
    """Splits documents into parent chunks and small sub-chunks."""

    def __init__(
        self,
        small_size: int = 256,
        small_overlap: int = 32,
        parent_size: int = 1536,
        parent_overlap: int = 128,
    ):
        self.small_size = small_size
        self.small_overlap = small_overlap
        self.parent_size = parent_size
        self.parent_overlap = parent_overlap
        self._enc = None
        self._init_encoder()

    def _init_encoder(self):
        try:
            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            logger.warning(f"tiktoken fallback: {e}")
            self._enc = None

    @lru_cache(maxsize=10000)
    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._enc:
            return len(self._enc.encode(text, disallowed_special=()))
        return len(text) // 2

    def chunk_document(
        self, doc_id: str, text: str, metadata: dict | None = None,
    ) -> tuple[list[SmallChunk], list[ParentChunkData]]:
        """Split a document into parent chunks and small sub-chunks.

        Returns:
            (small_chunks, parent_chunks) - small chunks for indexing,
            parent chunks for context store.
        """
        meta = metadata or {}
        logger.info(f"[Chunker] 开始处理文档: doc_id={doc_id}, 文本长度={len(text)} 字符")

        # Step 1: Split into structural sections
        logger.info("[Chunker] 步骤1: 分割文档为结构化段落...")
        sections = self._split_into_sections(text)
        logger.info(f"[Chunker] 步骤1完成: 分割为 {len(sections)} 个段落")

        # Step 2: Merge/split sections into parent-sized chunks
        logger.info("[Chunker] 步骤2: 合并/分割为父分块...")
        parent_texts = self._merge_to_target_size(sections, self.parent_size, self.parent_overlap)
        logger.info(f"[Chunker] 步骤2完成: 生成 {len(parent_texts)} 个父分块")

        all_small: list[SmallChunk] = []
        all_parent: list[ParentChunkData] = []

        for p_idx, (section_title, parent_text) in enumerate(parent_texts):
            parent_id = _make_id(doc_id, parent_text, f"p{p_idx}")
            all_parent.append(ParentChunkData(
                parent_id=parent_id,
                text=parent_text,
                doc_id=doc_id,
                section_title=section_title,
                metadata=meta,
            ))

            # Step 3: Sub-split parent into small chunks
            small_texts = self._split_text(parent_text, self.small_size, self.small_overlap)
            for s_idx, small_text in enumerate(small_texts):
                chunk_id = _make_id(doc_id, small_text, f"p{p_idx}s{s_idx}")
                all_small.append(SmallChunk(
                    chunk_id=chunk_id,
                    text=small_text,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    position=s_idx,
                    metadata={**meta, "doc_id": doc_id},
                ))

        logger.info(f"[Chunker] 处理完成: 生成 {len(all_small)} 个小分块, {len(all_parent)} 个父分块")
        return all_small, all_parent

    def _split_into_sections(self, text: str) -> list[tuple[str | None, str]]:
        """Split text into sections based on Markdown headings or paragraphs."""
        sections: list[tuple[str | None, str]] = []
        heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
        matches = list(heading_pattern.finditer(text))

        if matches:
            for i, match in enumerate(matches):
                title = match.group(2).strip()
                start = match.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                content = text[start:end].strip()
                if content:
                    sections.append((title, content))
            if matches[0].start() > 0:
                preamble = text[: matches[0].start()].strip()
                if preamble:
                    sections.insert(0, (None, preamble))
        else:
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            sections = [(None, p) for p in paragraphs]

        return sections if sections else [(None, text)]

    def _merge_to_target_size(
        self, sections: list[tuple[str | None, str]], target_size: int, overlap: int,
    ) -> list[tuple[str | None, str]]:
        result: list[tuple[str | None, str]] = []
        buffer_title: str | None = None
        buffer_text = ""

        for title, text in sections:
            if not text.strip():
                continue

            text_tokens = self._count_tokens(text)

            if text_tokens > target_size:
                if buffer_text:
                    result.append((buffer_title, buffer_text.strip()))
                    buffer_text = ""

                pieces = self._split_text(text, target_size, overlap)
                for piece in pieces:
                    result.append((title, piece))
                continue

            current_buffer_tokens = self._count_tokens(buffer_text)
            if current_buffer_tokens + text_tokens > target_size and buffer_text:
                result.append((buffer_title, buffer_text.strip()))
                buffer_text = text
                buffer_title = title
            else:
                buffer_text = (buffer_text + "\n\n" + text).strip() if buffer_text else text
                buffer_title = title

        if buffer_text.strip():
            result.append((buffer_title, buffer_text.strip()))
        return result

    def _split_text(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        if self._count_tokens(text) <= chunk_size:
            return [text]

        separators = ["\n\n", "\n", "。 ", ". ", "；", ";", " ", ""]
        return self._recursive_split(text, chunk_size, overlap, separators)

    def _recursive_split(
        self, text: str, chunk_size: int, overlap: int, separators: list[str]
    ) -> list[str]:
        """递归切分，增加了逃逸机制"""
        text_tokens = self._count_tokens(text)
        if text_tokens <= chunk_size:
            return [text]

        if len(separators) <= 1:
            return self._hard_split(text, chunk_size, overlap)

        res = []
        sep = separators[0]
        parts = text.split(sep) if sep else list(text)

        if len(parts) == 1:
            return self._recursive_split(text, chunk_size, overlap, separators[1:])

        current_chunk = ""
        for part in parts:
            candidate = (current_chunk + sep + part).strip() if current_chunk else part

            if self._count_tokens(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    res.append(current_chunk)
                    current_chunk = self._get_overlap_text(current_chunk, overlap) + sep + part
                    if self._count_tokens(current_chunk) > chunk_size:
                        sub_parts = self._recursive_split(current_chunk, chunk_size, overlap, separators[1:])
                        res.extend(sub_parts[:-1])
                        current_chunk = sub_parts[-1]
                else:
                    sub_parts = self._recursive_split(part, chunk_size, overlap, separators[1:])
                    res.extend(sub_parts[:-1])
                    current_chunk = sub_parts[-1]

        if current_chunk:
            res.append(current_chunk)
        return res

    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """从末尾截取指定数量的 token。"""
        if not text or overlap_tokens <= 0:
            return ""
        chars_to_take = int(overlap_tokens * 1.5)
        return text[-chars_to_take:]

    def _hard_split(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        """终极兜底方案：严格按步长截取字符串"""
        char_step = max(10, int((chunk_size - overlap) * 1.2))
        char_size = int(chunk_size * 1.2)

        chunks = []
        start = 0
        while start < len(text):
            end = start + char_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += char_step
            if start >= len(text):
                break
        return chunks
