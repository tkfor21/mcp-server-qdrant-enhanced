"""CUDA inference serialization in EnhancedFastEmbedProvider.

On hal, simultaneous searches into one shared ONNX Runtime CUDA session were
followed by Xid 31/13 MMU faults ("CUDA failure 700"). The provider must run
at most one inference at a time when FASTEMBED_CUDA=true, and must keep
parallel calls on CPU. These tests swap in a fake model so no real model or
GPU is needed.
"""

import asyncio
import threading
import time

import numpy as np
import pytest

from mcp_server_qdrant.embeddings import enhanced_fastembed
from mcp_server_qdrant.embeddings.enhanced_fastembed import EnhancedFastEmbedProvider


class _OverlapProbe:
    """Fake TextEmbedding that records how many calls run at once."""

    def __init__(self, *args, **kwargs):
        self._guard = threading.Lock()
        self.active = 0
        self.max_active = 0

    def _work(self, n):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.05)  # long enough for thread-pool calls to overlap
            for _ in range(n):  # lazy, like fastembed: work happens on iteration
                yield np.zeros(4, dtype=np.float32)
        finally:
            with self._guard:
                self.active -= 1

    def query_embed(self, queries):
        return self._work(len(queries))

    def passage_embed(self, documents):
        return self._work(len(documents))


class _Settings:
    def get_fastembed_model_for_collection(self, collection_name):
        return "fake-model"

    def get_vector_name_for_collection(self, collection_name):
        return "fake-vector"


def _provider(monkeypatch, cuda: bool) -> EnhancedFastEmbedProvider:
    monkeypatch.setenv("FASTEMBED_CUDA", "true" if cuda else "false")
    probe = _OverlapProbe()
    monkeypatch.setattr(enhanced_fastembed, "TextEmbedding", lambda *a, **k: probe)
    return EnhancedFastEmbedProvider(_Settings(), default_model="fake-model")


async def _burst(provider, n=6):
    calls = [provider.embed_query(f"q{i}", "c") for i in range(n // 2)]
    calls += [provider.embed_documents([f"d{i}", "x"], "c") for i in range(n - n // 2)]
    return await asyncio.gather(*calls)


async def test_cuda_serializes_concurrent_inference(monkeypatch):
    provider = _provider(monkeypatch, cuda=True)
    results = await _burst(provider)
    probe = provider._model_cache["fake-model"]
    assert probe.max_active == 1
    assert all(r is not None for r in results)
    assert len(results[0]) == 4  # embed_query returns one vector
    assert len(results[-1]) == 2  # embed_documents returns one per document


async def test_cpu_keeps_parallel_inference(monkeypatch):
    provider = _provider(monkeypatch, cuda=False)
    await _burst(provider)
    probe = provider._model_cache["fake-model"]
    assert provider._inference_lock is None
    assert probe.max_active > 1
