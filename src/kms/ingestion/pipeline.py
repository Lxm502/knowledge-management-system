"""Ingestion pipeline: load -> chunk -> embed -> store."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from rich.console import Console

from kms.config import KMSConfig
from kms.ingestion.chunker import HierarchicalChunker
from kms.ingestion.loader import load_file
from kms.ingestion.metadata import extract_metadata, generate_doc_id
from kms.store.bm25_index import BM25Index
from kms.store.doc_store import DocStore, ParentChunk
from kms.store.vector_store import ChromaVectorStore

console = Console()


class IngestionPipeline:
    """Orchestrates document ingestion into all stores."""

    def __init__(
        self,
        config: KMSConfig,
        vector_store: ChromaVectorStore,
        doc_store: DocStore,
        bm25_index: BM25Index,
    ):
        self._config = config
        self._vector_store = vector_store
        self._doc_store = doc_store
        self._bm25_index = bm25_index
        self._chunker = HierarchicalChunker(
            small_size=config.chunking.small_chunk_size,
            small_overlap=config.chunking.small_chunk_overlap,
            parent_size=config.chunking.parent_chunk_size,
            parent_overlap=config.chunking.parent_chunk_overlap,
        )

    def ingest_file(self, file_path: Path, tags: list[str] | None = None, file_hash: str | None = None) -> str:
        """Ingest a single file into the knowledge base.

        Returns the doc_id of the ingested document.
        """
        file_path = Path(file_path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        def _noop_progress(stage: str, message: str, current: int, total: int) -> None:
            del stage, message, current, total

        return self.ingest_file_with_progress(
            file_path=file_path,
            tags=tags,
            progress_callback=_noop_progress,
            file_hash=file_hash,
        )

    def ingest_file_with_progress(
        self,
        file_path: Path,
        tags: list[str] | None = None,
        progress_callback: Callable[[str, str, int, int], None] | None = None,
        file_hash: str | None = None,
        filename: str | None = None,
    ) -> str:
        """Ingest a single file while reporting progress.
        
        Args:
            file_path: 文件路径
            tags: 标签列表
            progress_callback: 进度回调函数
            file_hash: 文件哈希值
            filename: 原始文件名（如果与 file_path 不同）
        """
        file_path = Path(file_path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        cb = progress_callback or (lambda stage, message, current, total: None)
        cb("loading", "正在读取文件内容。", 0, 1)

        # 1. Load file
        doc = load_file(file_path)
        if not doc.text.strip():
            console.print(f"[yellow]Skipping empty file: {file_path}[/yellow]")
            return ""
        cb("loading", "文件内容读取完成。", 1, 1)

        # 2. Generate doc_id and check for duplicates
        doc_id = generate_doc_id(file_path, doc.text)
        file_meta = extract_metadata(file_path)
        
        # 使用原始文件名（如果提供）
        original_filename = filename or file_path.name

        # 3. Hierarchical chunk
        cb("chunking", "正在切分文档。", 0, 1)
        small_chunks, parent_chunks = self._chunker.chunk_document(
            doc_id=doc_id, text=doc.text, metadata=file_meta,
        )
        cb("chunking", f"文档切分完成，共 {len(small_chunks)} 个分块。", 1, 1)

        if not small_chunks:
            console.print(f"[yellow]No chunks generated for: {file_path}[/yellow]")
            return ""

        # 4. Store document metadata
        cb("storing", "正在写入文档元数据。", 0, 2)
        self._doc_store.store_document(
            doc_id=doc_id,
            source=str(file_path),
            filename=original_filename,
            file_type=doc.file_type,
            tags=tags,
            chunk_count=len(small_chunks),
            metadata=file_meta,
            file_hash=file_hash,
        )

        # 5. Store parent chunks in SQLite
        self._doc_store.store_parent_chunks([
            ParentChunk(
                parent_id=pc.parent_id,
                doc_id=pc.doc_id,
                text=pc.text,
                section_title=pc.section_title,
                metadata=pc.metadata,
            )
            for pc in parent_chunks
        ])
        cb("storing", "文档元数据写入完成。", 2, 2)

        # 6. Store small chunks in ChromaDB (with embeddings)
        total_chunks = len(small_chunks)
        cb("embedding", f"正在分批向量化并写入向量库，共 {total_chunks} 个分块需要处理。", 0, total_chunks)
        self._vector_store.add(
            chunk_ids=[sc.chunk_id for sc in small_chunks],
            texts=[sc.text for sc in small_chunks],
            parent_ids=[sc.parent_id for sc in small_chunks],
            metadatas=[sc.metadata for sc in small_chunks],
            embed_batch_size=self._config.ingestion.embed_batch_size,
            chroma_batch_size=self._config.ingestion.chroma_batch_size,
            max_retries=3,
            retry_backoff_seconds=1.0,
            progress_callback=lambda current, total: cb(
                "embedding",
                f"正在生成向量嵌入... ({current}/{total} 个分块已完成)",
                current,
                total,
            ),
        )
        cb("embedding", f"向量嵌入完成，共处理 {total_chunks} 个分块。", total_chunks, total_chunks)

        # 7. Add small chunks to BM25 index
        cb("bm25", "正在更新 BM25 索引。", 0, 1)
        self._bm25_index.add_documents(
            chunk_ids=[sc.chunk_id for sc in small_chunks],
            texts=[sc.text for sc in small_chunks],
        )
        cb("bm25", "BM25 索引更新完成。", 1, 1)

        console.print(
            f"[green]Ingested:[/green] {file_path.name} "
            f"({len(parent_chunks)} parent chunks, {len(small_chunks)} small chunks)"
        )
        return doc_id

    def ingest_directory(
        self, dir_path: Path, tags: list[str] | None = None, recursive: bool = True,
    ) -> list[str]:
        """Ingest all supported files in a directory."""
        dir_path = Path(dir_path).resolve()
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        supported = set(self._config.ingestion.supported_extensions)
        pattern = "**/*" if recursive else "*"
        files = [f for f in dir_path.glob(pattern) if f.is_file() and f.suffix.lower() in supported]

        doc_ids = []
        for file_path in sorted(files):
            try:
                doc_id = self.ingest_file(file_path, tags=tags)
                if doc_id:
                    doc_ids.append(doc_id)
            except Exception as e:
                console.print(f"[red]Error ingesting {file_path}: {e}[/red]")

        # Rebuild BM25 index after batch ingestion
        self._bm25_index.rebuild()
        self._bm25_index.save()

        console.print(f"\n[green]Total: {len(doc_ids)} files ingested.[/green]")
        return doc_ids

    def remove_document(self, doc_id: str) -> None:
        """Remove a document from all stores."""
        # Remove from vector store
        self._vector_store.delete_by_doc_id(doc_id)

        # Get chunk IDs for BM25 removal
        parent_ids = self._doc_store.get_all_parent_chunk_ids_for_doc(doc_id)

        # Remove from doc store
        self._doc_store.delete_document(doc_id)

        # BM25: we need to rebuild since we can't easily remove by doc_id
        # For now, just note that a full rebuild would be needed
        console.print(f"[green]Removed document: {doc_id}[/green]")
        console.print("[yellow]Note: Run 'kms rebuild-index' to update BM25 index.[/yellow]")
