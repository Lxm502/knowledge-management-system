"""Async ingestion task management with SQLite-backed job state."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from kms.config import load_config

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IngestJobStore:
    """SQLite-backed ingestion job state store."""

    def __init__(self, db_path: str):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _create_tables(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    job_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    upload_path TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    file_hash TEXT,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    message TEXT NOT NULL,
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 1,
                    progress_percent REAL NOT NULL DEFAULT 0.0,
                    doc_id TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_ingest_jobs_created_at ON ingest_jobs(created_at DESC);
                """
            )
            conn.commit()

    def create_job(self, filename: str, upload_path: str, tags: list[str], file_hash: str | None = None) -> dict:
        job_id = str(uuid.uuid4())
        created_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingest_jobs (
                    job_id, filename, upload_path, tags, file_hash, status, stage, message,
                    progress_current, progress_total, progress_percent, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    filename,
                    upload_path,
                    json.dumps(tags),
                    file_hash,
                    "queued",
                    "queued",
                    "任务已提交，等待后台处理。",
                    0,
                    1,
                    0.0,
                    created_at,
                ),
            )
            conn.commit()
        return self.get_job(job_id) or {}

    def get_job(self, job_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM ingest_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ingest_jobs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def mark_running(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, stage = ?, message = ?, started_at = ?
                WHERE job_id = ?
                """,
                ("running", "initializing", "后台任务开始执行。", _utc_now_iso(), job_id),
            )
            conn.commit()

    def update_progress(
        self,
        job_id: str,
        *,
        stage: str,
        message: str,
        current: int,
        total: int,
    ) -> None:
        safe_total = max(1, total)
        safe_current = max(0, min(current, safe_total))
        percent = round((safe_current / safe_total) * 100, 2)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET stage = ?, message = ?, progress_current = ?, progress_total = ?, progress_percent = ?
                WHERE job_id = ?
                """,
                (stage, message, safe_current, safe_total, percent, job_id),
            )
            conn.commit()

    def mark_succeeded(self, job_id: str, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, stage = ?, message = ?, progress_current = ?, progress_total = ?,
                    progress_percent = ?, doc_id = ?, error = NULL, finished_at = ?
                WHERE job_id = ?
                """,
                (
                    "succeeded",
                    "completed",
                    "导入完成。",
                    1,
                    1,
                    100.0,
                    doc_id,
                    _utc_now_iso(),
                    job_id,
                ),
            )
            conn.commit()

    def mark_failed(self, job_id: str, *, stage: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, stage = ?, message = ?, error = ?, finished_at = ?
                WHERE job_id = ?
                """,
                ("failed", stage, "导入失败。", error, _utc_now_iso(), job_id),
            )
            conn.commit()

    def mark_unfinished_failed(self, reason: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, stage = ?, message = ?, error = ?, finished_at = ?
                WHERE status IN ('queued', 'running')
                """,
                ("failed", "interrupted", "任务因服务重启被中断。", reason, _utc_now_iso()),
            )
            conn.commit()

    def mark_running_failed(self, reason: str) -> None:
        """Only mark running jobs as failed, keep queued jobs."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, stage = ?, message = ?, error = ?, finished_at = ?
                WHERE status = 'running'
                """,
                ("failed", "interrupted", "任务因服务重启被中断。", reason, _utc_now_iso()),
            )
            conn.commit()

    def mark_cancelled(self, job_id: str) -> bool:
        """Mark a job as cancelled. Returns True if successful."""
        job = self.get_job(job_id)
        if not job or job["status"] not in ("queued", "running"):
            return False
        
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, stage = ?, message = ?, error = ?, finished_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                ("cancelled", "cancelled", "任务已被用户取消。", "用户主动取消", _utc_now_iso(), job_id),
            )
            conn.commit()
        return True

    def delete_job(self, job_id: str) -> bool:
        """Delete a job record. Returns True if successful."""
        job = self.get_job(job_id)
        if not job:
            return False
        
        # Only allow deleting completed, failed, or cancelled jobs
        if job["status"] not in ("succeeded", "failed", "cancelled"):
            return False
        
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM ingest_jobs WHERE job_id = ?",
                (job_id,),
            )
            conn.commit()
        return True

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict:
        file_hash = None
        try:
            # Try to access file_hash column
            file_hash = row["file_hash"]
        except (KeyError, IndexError):
            # file_hash column doesn't exist
            file_hash = None
        
        return {
            "job_id": row["job_id"],
            "filename": row["filename"],
            "upload_path": row["upload_path"],
            "tags": json.loads(row["tags"] or "[]"),
            "file_hash": file_hash,
            "status": row["status"],
            "stage": row["stage"],
            "message": row["message"],
            "progress_current": row["progress_current"],
            "progress_total": row["progress_total"],
            "progress_percent": row["progress_percent"],
            "doc_id": row["doc_id"],
            "error": row["error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }


def build_ingestion_components(config_path: str) -> dict:
    """Build only ingestion-related components (no LLM/reranker)."""
    logger.info("[IngestTasks] 开始构建处理组件...")
    
    from kms.models.embedding import create_embedding
    from kms.store.bm25_index import BM25Index
    from kms.store.doc_store import DocStore
    from kms.store.vector_store import ChromaVectorStore

    logger.info("[IngestTasks] 加载配置...")
    config = load_config(config_path)
    
    logger.info("[IngestTasks] 创建嵌入模型...")
    embedding = create_embedding(config.embedding)
    
    logger.info("[IngestTasks] 创建文档存储...")
    doc_store = DocStore(config.storage.doc_store_path)
    
    logger.info("[IngestTasks] 创建向量存储...")
    vector_store = ChromaVectorStore(
        config.storage.chroma_path,
        config.storage.collection_name,
        embedding,
    )
    
    logger.info("[IngestTasks] 创建 BM25 索引...")
    bm25_index = BM25Index(config.storage.bm25_index_path)
    bm25_index.load()
    
    logger.info("[IngestTasks] 组件构建完成")
    return {
        "config": config,
        "embedding": embedding,
        "doc_store": doc_store,
        "vector_store": vector_store,
        "bm25_index": bm25_index,
    }


class IngestTaskManager:
    """In-process async ingestion queue with a single worker."""

    def __init__(
        self,
        *,
        config_path: str,
        job_store: IngestJobStore,
        component_builder: Callable[[str], dict] = build_ingestion_components,
    ):
        self._config_path = config_path
        self._job_store = job_store
        self._component_builder = component_builder
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._cancelled_jobs: set[str] = set()  # Track cancelled job IDs

    async def start(self) -> None:
        logger.info("[TaskManager] 启动任务管理器...")
        # Only mark running jobs as failed (not queued ones)
        self._job_store.mark_running_failed("服务在任务完成前重启。")
        if not self._worker_task or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="kms-ingest-worker")
            logger.info("[TaskManager] Worker 任务已创建")
        else:
            logger.info("[TaskManager] Worker 任务已在运行")

    async def stop(self) -> None:
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def submit(self, filename: str, upload_path: str, tags: list[str], file_hash: str | None = None) -> dict:
        logger.info(f"[TaskManager] 提交新任务: filename={filename}")
        job = self._job_store.create_job(filename=filename, upload_path=upload_path, tags=tags, file_hash=file_hash)
        logger.info(f"[TaskManager] 任务已创建: job_id={job['job_id']}")
        await self._queue.put(job["job_id"])
        logger.info(f"[TaskManager] 任务已加入队列: job_id={job['job_id']}, 队列大小={self._queue.qsize()}")
        return job

    def get_job(self, job_id: str) -> dict | None:
        return self._job_store.get_job(job_id)

    def list_jobs(self, limit: int = 50) -> list[dict]:
        return self._job_store.list_jobs(limit=limit)

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a job. Returns True if successful."""
        job = self._job_store.get_job(job_id)
        if not job or job["status"] not in ("queued", "running"):
            return False
        
        # Add to cancelled set so worker can check
        self._cancelled_jobs.add(job_id)
        
        # Mark as cancelled in database
        success = self._job_store.mark_cancelled(job_id)
        
        # Delete upload file if exists
        if success:
            upload_path = Path(job["upload_path"])
            if upload_path.exists():
                try:
                    upload_path.unlink()
                except Exception:
                    pass
        
        return success

    def is_cancelled(self, job_id: str) -> bool:
        """Check if a job has been cancelled."""
        return job_id in self._cancelled_jobs

    def delete_job(self, job_id: str) -> bool:
        """Delete a job record. Returns True if successful."""
        return self._job_store.delete_job(job_id)

    async def _worker_loop(self) -> None:
        logger.info("[Worker] Worker 循环已启动，等待任务...")
        while True:
            logger.info("[Worker] 等待从队列获取任务...")
            job_id = await self._queue.get()
            logger.info(f"[Worker] 获取到任务: {job_id}")
            try:
                logger.info(f"[Worker] 开始处理任务: {job_id}")
                await asyncio.to_thread(self._process_job, job_id)
                logger.info(f"[Worker] 任务处理完成: {job_id}")
            except Exception as e:
                logger.error(f"[Worker] 任务处理失败: {job_id}, 错误: {e}")
            finally:
                self._queue.task_done()
                logger.info(f"[Worker] 任务已标记完成: {job_id}")

    def _process_job(self, job_id: str) -> None:
        from kms.ingestion.pipeline import IngestionPipeline

        job = self._job_store.get_job(job_id)
        if not job:
            logger.warning(f"[IngestTasks] 任务不存在: {job_id}")
            return

        # Check if job was cancelled before starting
        if self.is_cancelled(job_id):
            logger.info(f"[IngestTasks] 任务已取消: {job_id}")
            return

        current_stage = "initializing"
        logger.info(f"[IngestTasks] 开始处理任务: {job_id}")
        self._job_store.mark_running(job_id)
        upload_path = Path(job["upload_path"])
        components: dict | None = None

        try:
            logger.info("[IngestTasks] 初始化处理组件...")
            components = self._component_builder(self._config_path)
            
            logger.info("[IngestTasks] 创建处理管道...")
            pipeline = IngestionPipeline(
                config=components["config"],
                vector_store=components["vector_store"],
                doc_store=components["doc_store"],
                bm25_index=components["bm25_index"],
            )

            def _on_progress(stage: str, message: str, current: int, total: int) -> None:
                nonlocal current_stage
                # Check for cancellation during processing
                if self.is_cancelled(job_id):
                    raise RuntimeError("任务已被取消")
                current_stage = stage
                logger.info(f"[IngestTasks] 进度更新: stage={stage}, message={message}, progress={current}/{total}")
                self._job_store.update_progress(
                    job_id,
                    stage=stage,
                    message=message,
                    current=current,
                    total=total,
                )

            logger.info(f"[IngestTasks] 开始处理文件: {upload_path}")
            doc_id = pipeline.ingest_file_with_progress(
                upload_path,
                tags=job["tags"],
                progress_callback=_on_progress,
                file_hash=job.get("file_hash", None) if isinstance(job, dict) else None,
                filename=job.get("filename", None) if isinstance(job, dict) else None,
            )
            
            # Check for cancellation before BM25 rebuild
            if self.is_cancelled(job_id):
                return
            
            self._job_store.update_progress(
                job_id,
                stage="bm25",
                message="正在重建 BM25 索引。",
                current=0,
                total=1,
            )
            components["bm25_index"].rebuild()
            components["bm25_index"].save()
            self._job_store.update_progress(
                job_id,
                stage="bm25",
                message="BM25 索引更新完成。",
                current=1,
                total=1,
            )
            if not doc_id:
                raise RuntimeError("文件未提取到有效文本内容。")
            self._job_store.mark_succeeded(job_id, doc_id=doc_id)
        except Exception as exc:
            # Don't mark as failed if it was cancelled
            if not self.is_cancelled(job_id):
                self._job_store.mark_failed(job_id, stage=current_stage, error=str(exc))
        finally:
            if components and "doc_store" in components:
                try:
                    components["doc_store"].close()
                except Exception:
                    pass
            upload_path.unlink(missing_ok=True)
