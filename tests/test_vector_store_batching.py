from __future__ import annotations

import importlib
import sys
import types


class _FakeCollection:
    def __init__(self) -> None:
        self.add_calls: list[dict] = []

    def add(self, *, ids, embeddings, documents, metadatas):
        self.add_calls.append(
            {
                "ids": list(ids),
                "embeddings": list(embeddings),
                "documents": list(documents),
                "metadatas": list(metadatas),
            }
        )


class _FakeClient:
    def __init__(self, *, path: str):
        self.path = path
        self.collection = _FakeCollection()

    def get_or_create_collection(self, *, name: str, metadata: dict):
        del name, metadata
        return self.collection


class _FakeEmbedding:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(i)] for i, _ in enumerate(texts)]


def test_add_batches_embedding_and_chroma_writes(monkeypatch):
    fake_chromadb = types.SimpleNamespace(PersistentClient=_FakeClient)
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)
    module = importlib.import_module("kms.store.vector_store")
    ChromaVectorStore = module.ChromaVectorStore

    embedding = _FakeEmbedding()
    store = ChromaVectorStore(path="./tmp", collection_name="test", embedding_fn=embedding)
    progress_events: list[tuple[int, int]] = []

    count = 10
    store.add(
        chunk_ids=[f"id-{i}" for i in range(count)],
        texts=[f"text-{i}" for i in range(count)],
        parent_ids=[f"p-{i}" for i in range(count)],
        metadatas=[{"doc_id": "d"} for _ in range(count)],
        embed_batch_size=3,
        chroma_batch_size=4,
        progress_callback=lambda current, total: progress_events.append((current, total)),
    )

    assert [len(x) for x in embedding.calls] == [3, 3, 3, 1]
    assert [len(x["ids"]) for x in store._collection.add_calls] == [4, 4, 2]
    assert progress_events[-1] == (10, 10)
