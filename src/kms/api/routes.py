"""FastAPI route definitions."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from kms.api.ingest_tasks import IngestJobStore, IngestTaskManager
from kms.config import load_config

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    filename: str | None = None
    file_type: str
    tags: list[str]
    chunk_count: int


class IngestSubmitResponse(BaseModel):
    job_id: str
    status: str
    filename: str
    created_at: str


class UpdateTagsRequest(BaseModel):
    tags: list[str]


def create_router(config_path: str) -> APIRouter:
    """Create API router with all endpoints."""
    router = APIRouter()
    app_config = load_config(config_path)
    job_store = IngestJobStore(app_config.storage.doc_store_path)
    task_manager = IngestTaskManager(config_path=config_path, job_store=job_store)

    # Lazy-init components on first request
    _components: dict = {}

    def _get_components():
        if not _components:
            from kms.cli import _build_components
            try:
                _components.update(_build_components(config_path))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Component initialization failed: {e}") from e
        return _components

    @router.on_event("startup")
    async def _on_startup() -> None:
        if app_config.ingestion.async_enabled:
            logger.info("[Routes] 启动任务管理器...")
            # Start task manager
            await task_manager.start()
            # Re-queue any jobs that were left in 'queued' state
            # This is crucial for hot reload scenarios
            queued_jobs = task_manager.list_jobs(limit=100)
            queued_count = 0
            for job in queued_jobs:
                if job["status"] == "queued":
                    await task_manager._queue.put(job["job_id"])
                    queued_count += 1
            if queued_count > 0:
                logger.info(f"[Routes] 重新提交了 {queued_count} 个任务")
            else:
                logger.info("[Routes] 没有待处理的任务")

    @router.on_event("shutdown")
    async def _on_shutdown() -> None:
        if app_config.ingestion.async_enabled:
            await task_manager.stop()

    def _job_public_view(job: dict) -> dict:
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "filename": job["filename"],
            "stage": job["stage"],
            "message": job["message"],
            "progress_percent": job["progress_percent"],
            "doc_id": job["doc_id"],
            "error": job["error"],
            "created_at": job["created_at"],
            "started_at": job["started_at"],
            "finished_at": job["finished_at"],
        }

    @router.post("/ingest", response_model=IngestSubmitResponse, status_code=202)
    async def ingest_file(
        file: UploadFile = File(...),
        tags: list[str] = Query(default=[]),
    ):
        """Submit an async ingestion job and return job metadata."""
        if not app_config.ingestion.async_enabled:
            raise HTTPException(status_code=503, detail="Async ingestion is disabled in configuration.")

        upload_dir = Path(app_config.ingestion.upload_tmp_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "upload").suffix
        tmp_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
        max_bytes = app_config.ingestion.max_upload_mb * 1024 * 1024
        written = 0
        file_hash = None
        try:
            # Calculate file hash to check for duplicates
            hasher = hashlib.sha256()
            
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File too large. Max allowed size is {app_config.ingestion.max_upload_mb} MB.",
                        )
                    out.write(chunk)
                    hasher.update(chunk)
            
            file_hash = hasher.hexdigest()
            
            if written == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            
            # Check for duplicate files in database
            components = _get_components()
            existing_docs = components["doc_store"].list_documents()
            for doc in existing_docs:
                # 安全检查 file_hash 属性
                doc_file_hash = getattr(doc, 'file_hash', None)
                if doc_file_hash == file_hash:
                    raise HTTPException(
                        status_code=409,
                        detail="文件已经存在数据库中！",
                    )
            
            # 确保使用原始文件名，而不是临时文件名
            original_filename = file.filename or "unknown_file"
            job = await task_manager.submit(
                filename=original_filename,
                upload_path=str(tmp_path),
                tags=tags,
                file_hash=file_hash,
            )
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            if isinstance(e, HTTPException):
                raise
            raise HTTPException(status_code=500, detail=f"Failed to enqueue ingestion job: {e}") from e
        finally:
            await file.close()
        return IngestSubmitResponse(
            job_id=job["job_id"],
            status=job["status"],
            filename=job["filename"],
            created_at=job["created_at"],
        )

    @router.get("/ingest/jobs/{job_id}", response_model=dict)
    async def get_ingest_job(job_id: str):
        """Get async ingestion job status."""
        job = task_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Ingestion job not found: {job_id}")
        return _job_public_view(job)

    @router.get("/ingest/jobs", response_model=list[dict])
    async def list_ingest_jobs(limit: int = Query(default=50, ge=1, le=200)):
        """List ingestion jobs ordered by created time desc."""
        jobs = task_manager.list_jobs(limit=limit)
        return [_job_public_view(job) for job in jobs]

    @router.delete("/ingest/jobs/{job_id}")
    async def cancel_ingest_job(job_id: str):
        """Cancel an ingestion job."""
        success = await task_manager.cancel_job(job_id)
        if not success:
            raise HTTPException(status_code=400, detail="Cannot cancel job. Job may not exist or already completed.")
        return {"status": "cancelled", "job_id": job_id}

    @router.delete("/ingest/jobs/{job_id}/record")
    async def delete_ingest_job_record(job_id: str):
        """Delete an ingestion job record (only for completed/failed/cancelled jobs)."""
        success = task_manager.delete_job(job_id)
        if not success:
            raise HTTPException(status_code=400, detail="Cannot delete job. Job may not exist or still in progress.")
        return {"status": "deleted", "job_id": job_id}

    @router.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest):
        """Ask a question against the knowledge base."""
        from kms.query.engine import QueryEngine

        components = _get_components()
        if not components["doc_store"].list_documents():
            return QueryResponse(
                answer="知识库为空，请先在“文档导入”里上传并导入文件，再进行提问。",
                sources=[],
            )

        engine = QueryEngine(
            config=components["config"],
            llm=components["llm"],
            embedding=components["embedding"],
            retriever=components["retriever"],
            reranker=components["rerank_stage"],
            doc_store=components["doc_store"],
        )

        try:
            result = engine.query(request.question)
        except Exception as e:
            return QueryResponse(
                answer=(
                    f"查询失败：{e}\n\n"
                    "请检查：1) DASHSCOPE_API_KEY 是否可用；"
                    "2) DashScope 网络连通性；"
                    "3) 模型名和 base_url 配置是否正确。"
                ),
                sources=[],
            )
        sources = [
            {
                "parent_id": s.parent_id,
                "section_title": s.section_title,
                "doc_id": s.doc_id,
                "text_preview": s.text[:200] + "..." if len(s.text) > 200 else s.text,
            }
            for s in result.sources
        ]

        return QueryResponse(answer=result.answer, sources=sources)

    @router.get("/documents", response_model=list[DocumentInfo])
    async def list_documents():
        """List all ingested documents."""
        components = _get_components()
        docs = components["doc_store"].list_documents()
        return [
            DocumentInfo(
                doc_id=d.doc_id, source=d.source, filename=d.filename,
                file_type=d.file_type, tags=d.tags, chunk_count=d.chunk_count,
            )
            for d in docs
        ]

    @router.delete("/documents/{doc_id}")
    async def delete_document(doc_id: str):
        """Delete a document by ID."""
        from kms.ingestion.pipeline import IngestionPipeline

        components = _get_components()
        try:
            pipeline = IngestionPipeline(
                config=components["config"],
                vector_store=components["vector_store"],
                doc_store=components["doc_store"],
                bm25_index=components["bm25_index"],
            )
            pipeline.remove_document(doc_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Delete failed: {e}") from e
        return {"status": "removed", "doc_id": doc_id}

    @router.patch("/documents/{doc_id}/tags")
    async def update_document_tags(doc_id: str, request: UpdateTagsRequest):
        """Update tags for a document."""
        components = _get_components()
        success = components["doc_store"].update_document_tags(doc_id, request.tags)
        if not success:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        return {"status": "updated", "doc_id": doc_id, "tags": request.tags}

    @router.get("/diagnose")
    async def diagnose():
        """诊断知识库状态"""
        components = _get_components()
        
        # 检查 ChromaDB 状态
        vector_diagnosis = components["vector_store"].diagnose()
        
        # 检查 BM25 状态
        bm25_size = components["bm25_index"].size
        
        # 检查文档数量
        docs = components["doc_store"].list_documents()
        
        # 检查父分块数量
        conn = sqlite3.connect(components["config"].storage.doc_store_path)
        parent_count = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0]
        
        # 获取一些父分块样本
        parent_samples = conn.execute("SELECT parent_id, doc_id FROM parent_chunks LIMIT 3").fetchall()
        conn.close()
        
        # 检查 ChromaDB 中的 parent_id 和 SQLite 中的是否匹配
        chroma_parent_ids = []
        if vector_diagnosis.get("sample"):
            # 从 ChromaDB 获取一些样本的 parent_id
            results = components["vector_store"]._collection.peek(limit=5)
            if results["metadatas"]:
                chroma_parent_ids = [m.get("parent_id", "") for m in results["metadatas"]]
        
        return {
            "vector_store": vector_diagnosis,
            "bm25_index_size": bm25_size,
            "document_count": len(docs),
            "parent_chunk_count": parent_count,
            "parent_samples": [{"parent_id": p[0], "doc_id": p[1]} for p in parent_samples],
            "chroma_parent_ids": chroma_parent_ids[:5],
            "recommendation": "如果 parent_id 不匹配，请删除旧数据并重新导入文件" if parent_count == 0 or not chroma_parent_ids else "数据状态正常",
        }

    return router
