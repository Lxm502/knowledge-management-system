from __future__ import annotations

import importlib
import sys
import types

from kms.config import EmbeddingConfig


class _FakeOpenAIEmbeddings:
    last_kwargs: dict | None = None

    def __init__(self, **kwargs):
        _FakeOpenAIEmbeddings.last_kwargs = dict(kwargs)

    def embed_documents(self, texts):
        self.last_texts = list(texts)
        return [[0.1] for _ in texts]

    def embed_query(self, query):
        self.last_query = query
        return [0.2]


def test_openai_embedding_disables_ctx_length_check(monkeypatch):
    fake_module = types.SimpleNamespace(OpenAIEmbeddings=_FakeOpenAIEmbeddings)
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "k")
    embedding_module = importlib.import_module("kms.models.embedding")

    cfg = EmbeddingConfig(
        provider="openai",
        model="text-embedding-v3",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_env="DASHSCOPE_API_KEY",
    )
    embedding_module.create_embedding(cfg)
    assert _FakeOpenAIEmbeddings.last_kwargs is not None
    assert _FakeOpenAIEmbeddings.last_kwargs["check_embedding_ctx_length"] is False


def test_embed_texts_normalizes_non_string_inputs(monkeypatch):
    fake_module = types.SimpleNamespace(OpenAIEmbeddings=_FakeOpenAIEmbeddings)
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "k")
    embedding_module = importlib.import_module("kms.models.embedding")

    cfg = EmbeddingConfig(provider="openai", api_key_env="DASHSCOPE_API_KEY")
    emb = embedding_module.create_embedding(cfg)
    vectors = emb.embed_texts(["ok", "", None, 123])  # type: ignore[arg-type]

    assert vectors == [[0.1], [0.1], [0.1], [0.1]]
    assert emb._embeddings.last_texts == ["ok", " ", " ", "123"]  # type: ignore[attr-defined]
