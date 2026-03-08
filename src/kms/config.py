"""Configuration loading and validation."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "qwen3.5-plus"
    base_url: str | None = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env: str = "DASHSCOPE_API_KEY"
    temperature: float = 0.3
    max_tokens: int = 2048


class EmbeddingConfig(BaseModel):
    provider: str = "huggingface"
    model: str = "BAAI/bge-m3"
    dimension: int = 1024
    base_url: str | None = None
    api_key_env: str | None = None


class RerankerConfig(BaseModel):
    provider: str = "none"
    model: str = "BAAI/bge-reranker-v2-m3"
    api_key_env: str | None = None


class ChunkingConfig(BaseModel):
    small_chunk_size: int = 256
    small_chunk_overlap: int = 32
    parent_chunk_size: int = 1536
    parent_chunk_overlap: int = 128


class RetrievalConfig(BaseModel):
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 7
    max_parent_chunks: int = 5


class StorageConfig(BaseModel):
    chroma_path: str = "./data/chroma_db"
    doc_store_path: str = "./data/doc_store.db"
    bm25_index_path: str = "./data/bm25_index.pkl"
    collection_name: str = "kms_default"


class IngestionConfig(BaseModel):
    supported_extensions: list[str] = Field(default_factory=lambda: [
        ".md", ".pdf", ".txt", ".html", ".py", ".js", ".ts", ".java", ".go", ".rs"
    ])
    async_enabled: bool = True
    embed_batch_size: int = 10
    chroma_batch_size: int = 256
    max_upload_mb: int = 200
    upload_tmp_dir: str = "./data/uploads"
    job_poll_interval_ms: int = 1000

    @field_validator("embed_batch_size")
    @classmethod
    def validate_embed_batch_size(cls, v: int) -> int:
        if v > 10:
            raise ValueError("embed_batch_size 不能超过 10，API 最大支持 10")
        if v < 1:
            raise ValueError("embed_batch_size 必须大于 0")
        return v


class KMSConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)


def _load_dotenv() -> None:
    """Best-effort load of local .env without forcing the dependency."""
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    load_dotenv(override=False)


def load_config(config_path: str | Path = "config/default.yaml") -> KMSConfig:
    """Load configuration from YAML file."""
    _load_dotenv()
    path = Path(config_path)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return KMSConfig(**data)
    return KMSConfig()
