from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest


class _FakeCrossEncoder:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def predict(self, pairs):
        return [0.8 for _ in pairs]


def test_cross_encoder_accepts_existing_local_path(monkeypatch, tmp_path: Path):
    fake_sentence_transformers = types.SimpleNamespace(CrossEncoder=_FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence_transformers)
    reranker_module = importlib.import_module("kms.models.reranker")
    CrossEncoderReranker = reranker_module.CrossEncoderReranker

    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    reranker = CrossEncoderReranker(str(model_dir))
    assert reranker._model.model_name == str(model_dir)


def test_cross_encoder_rejects_missing_local_path(monkeypatch):
    fake_sentence_transformers = types.SimpleNamespace(CrossEncoder=_FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence_transformers)
    reranker_module = importlib.import_module("kms.models.reranker")
    CrossEncoderReranker = reranker_module.CrossEncoderReranker

    with pytest.raises(ValueError, match="does not exist"):
        CrossEncoderReranker(r".\missing\local-model")
