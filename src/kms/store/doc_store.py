"""SQLite-backed document and parent chunk store."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ParentChunk:
    """A parent chunk containing expanded context."""
    parent_id: str
    doc_id: str
    text: str
    section_title: str | None
    metadata: dict


@dataclass
class DocumentInfo:
    """Metadata about an ingested document."""
    doc_id: str
    source: str
    filename: str  # 原始文件名
    file_type: str
    tags: list[str]
    chunk_count: int
    metadata: dict
    file_hash: str | None = None


class DocStore:
    """SQLite store for parent chunks and document metadata."""

    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                filename TEXT,
                file_type TEXT NOT NULL,
                tags TEXT DEFAULT '[]',
                file_hash TEXT,
                chunk_count INTEGER DEFAULT 0,
                metadata TEXT DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS parent_chunks (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                text TEXT NOT NULL,
                section_title TEXT,
                metadata TEXT DEFAULT '{}',
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(doc_id);
        """)
        self._conn.execute("PRAGMA foreign_keys = ON")
        
        # 迁移：检查并添加缺失的列
        self._migrate_add_column_if_missing("documents", "filename", "TEXT")
        
        self._conn.commit()

    def _migrate_add_column_if_missing(self, table: str, column: str, column_type: str) -> None:
        """检查表是否有指定列，如果没有则添加。"""
        cursor = self._conn.execute(f"PRAGMA table_info({table})")
        columns = [row[1] for row in cursor.fetchall()]
        if column not in columns:
            logger.info(f"[DocStore] 迁移：添加列 {table}.{column}")
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")

    def store_document(self, doc_id: str, source: str, file_type: str,
                       tags: list[str] | None = None, chunk_count: int = 0,
                       metadata: dict | None = None, file_hash: str | None = None,
                       filename: str | None = None) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO documents (doc_id, source, filename, file_type, tags, file_hash, chunk_count, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, source, filename, file_type, json.dumps(tags or []),
             file_hash, chunk_count, json.dumps(metadata or {})),
        )
        self._conn.commit()

    def store_parent_chunks(self, chunks: list[ParentChunk]) -> None:
        self._conn.executemany(
            "INSERT OR REPLACE INTO parent_chunks (parent_id, doc_id, text, section_title, metadata) "
            "VALUES (?, ?, ?, ?, ?)",
            [(c.parent_id, c.doc_id, c.text, c.section_title, json.dumps(c.metadata))
             for c in chunks],
        )
        self._conn.commit()

    def get_parent_chunk(self, parent_id: str) -> ParentChunk | None:
        row = self._conn.execute(
            "SELECT * FROM parent_chunks WHERE parent_id = ?", (parent_id,)
        ).fetchone()
        if not row:
            return None
        return self._row_to_parent_chunk(row)

    def get_parent_chunks(self, parent_ids: list[str]) -> list[ParentChunk]:
        if not parent_ids:
            return []
        placeholders = ",".join("?" * len(parent_ids))
        rows = self._conn.execute(
            f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
            parent_ids,
        ).fetchall()
        logger.info(f"[DocStore] 查询 {len(parent_ids)} 个 parent_id，找到 {len(rows)} 条记录")
        if rows:
            logger.info(f"[DocStore] 样本 parent_id: {rows[0]['parent_id'][:20]}...")
        # Preserve order of parent_ids
        chunk_map = {self._row_to_parent_chunk(r).parent_id: self._row_to_parent_chunk(r) for r in rows}
        return [chunk_map[pid] for pid in parent_ids if pid in chunk_map]

    def list_documents(self) -> list[DocumentInfo]:
        rows = self._conn.execute("SELECT * FROM documents ORDER BY source").fetchall()
        documents = []
        for r in rows:
            file_hash = None
            filename = None
            try:
                file_hash = r["file_hash"]
            except (KeyError, IndexError):
                file_hash = None
            try:
                filename = r["filename"]
            except (KeyError, IndexError):
                filename = None
            documents.append(DocumentInfo(
                doc_id=r["doc_id"], source=r["source"], filename=filename or r["source"],
                file_type=r["file_type"],
                tags=json.loads(r["tags"]), chunk_count=r["chunk_count"],
                metadata=json.loads(r["metadata"]),
                file_hash=file_hash,
            ))
        return documents

    def delete_document(self, doc_id: str) -> None:
        self._conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
        self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self._conn.commit()

    def update_document_tags(self, doc_id: str, tags: list[str]) -> bool:
        """Update tags for a document. Returns True if successful."""
        cursor = self._conn.execute(
            "UPDATE documents SET tags = ? WHERE doc_id = ?",
            (json.dumps(tags), doc_id),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def get_all_parent_chunk_ids_for_doc(self, doc_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT parent_id FROM parent_chunks WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        return [r["parent_id"] for r in rows]

    @staticmethod
    def _row_to_parent_chunk(row: sqlite3.Row) -> ParentChunk:
        return ParentChunk(
            parent_id=row["parent_id"],
            doc_id=row["doc_id"],
            text=row["text"],
            section_title=row["section_title"],
            metadata=json.loads(row["metadata"]),
        )

    def close(self) -> None:
        self._conn.close()
