import pytest

from app.core.retriever import Retriever
from app.core.store import ChromaStore


class FakeEmbedder:
    dimension = 3

    def encode_query(self, question: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def make_store(tmp_path) -> ChromaStore:
    store = ChromaStore(tmp_path / "chroma", "test")
    store.add(
        ids=["a", "b"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        documents=["相关内容", "无关内容"],
        metadatas=[
            {"file": "a.md", "path": "a.md", "chunk": 0, "page": 0, "file_hash": "1"},
            {"file": "b.md", "path": "b.md", "chunk": 0, "page": 0, "file_hash": "2"},
        ],
    )
    return store


def test_retrieve_orders_by_similarity(tmp_path):
    retriever = Retriever(FakeEmbedder(), make_store(tmp_path), top_k=2)
    hits = retriever.retrieve("问题")
    assert len(hits) == 2
    assert hits[0].source == "a.md"
    assert hits[0].score > hits[1].score


def test_empty_store_returns_no_hits(tmp_path):
    store = ChromaStore(tmp_path / "chroma", "test")
    retriever = Retriever(FakeEmbedder(), store, top_k=3)
    assert retriever.retrieve("问题") == []


def test_threshold_filters_low_score(tmp_path):
    retriever = Retriever(FakeEmbedder(), make_store(tmp_path), top_k=2, min_score=0.5)
    hits = retriever.retrieve("问题")
    assert [hit.source for hit in hits] == ["a.md"]


def test_threshold_logs_filtered_chunks(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="app.core.retriever")
    retriever = Retriever(FakeEmbedder(), make_store(tmp_path), top_k=2, min_score=0.5)
    retriever.retrieve("问题")
    assert "阈值过滤" in caplog.text
    assert "b.md" in caplog.text


def test_zero_threshold_keeps_all(tmp_path):
    retriever = Retriever(FakeEmbedder(), make_store(tmp_path), top_k=2, min_score=0.0)
    assert len(retriever.retrieve("问题")) == 2


def test_top_k_zero_is_rejected(tmp_path):
    retriever = Retriever(FakeEmbedder(), make_store(tmp_path), top_k=2)

    with pytest.raises(ValueError):
        retriever.retrieve("问题", top_k=0)
