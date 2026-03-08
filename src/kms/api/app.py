"""FastAPI application factory."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from kms.api.routes import create_router

# 配置日志输出
# 默认只显示警告和错误，可通过环境变量 LOG_LEVEL 调整
log_level = getattr(logging, os.environ.get("LOG_LEVEL", "WARNING").upper(), logging.WARNING)

logging.basicConfig(
    level=log_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    force=True,
)

# 降低第三方库的日志级别（避免过多输出）
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

_STATIC_DIR = Path(__file__).parent.parent / "static"


def create_app(config_path: str = "config/default.yaml") -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="KMS - Knowledge Management System",
        description="Knowledge base with RAG (Small-to-Big + Hybrid + Rerank)",
        version="0.1.0",
    )

    router = create_router(config_path)
    app.include_router(router, prefix="/api")

    @app.get("/")
    def index():
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    return app

# Create a default app instance for uvicorn
app = create_app()
