"""Shared fixtures. Every model is replaced, so no weights are downloaded."""

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

import pipeline
from ingest import SourceIndex


def fake_embed(texts):
    """Bag-of-words vectors: texts that share words score higher."""
    vectors = np.zeros((len(texts), 512), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.removeprefix(pipeline.QUERY_PREFIX).lower().split():
            vectors[row, zlib.crc32(word.strip(".,?").encode()) % 512] += 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch):
    """Fail loudly if a test tries to load real weights."""

    def blocked():
        raise AssertionError("A test tried to load a real model")

    for loader in ("load_asr", "load_embedder", "load_tts", "load_llm"):
        monkeypatch.setattr(pipeline, loader, blocked)
    monkeypatch.setattr(pipeline, "embed", fake_embed)


@pytest.fixture
def index():
    idx = SourceIndex()
    idx.add(
        "resume.pdf", "doc", [(1, "Priya built search systems in Python.")], fake_embed
    )
    idx.add(
        "example.com/faiss", "web", [(None, "FAISS is a vector library.")], fake_embed
    )
    return idx
