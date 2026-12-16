import pytest

from app.core.store import ChromaStore, EmbeddingMismatchError


def add_vector(store: ChromaStore, dim: int = 3) -> None:
    store.add(
        ids=["a"],
        embeddings=[[1.0] * dim],
        documents=["内容"],
        metadatas=[{"file": "a.md", "path": "a.md", "chunk": 0, "page": 0, "file_hash": "1"}],
    )


def test_same_model_keeps_index(tmp_path):
    store = ChromaStore(tmp_path / "chroma", "test", embed_model="model-a", dimension=3)
    add_vector(store)
    store.ensure_compatible("model-a", 3)
    assert store.count() == 1


def test_dimension_mismatch_raises_and_keeps_index(tmp_path):
    store = ChromaStore(tmp_path / "chroma", "test", embed_model="model-a", dimension=3)
    add_vector(store)
    with pytest.raises(EmbeddingMismatchError):
        store.ensure_compatible("model-b", 4)
    assert store.count() == 1


def test_model_mismatch_with_same_dim_raises(tmp_path):
    store = ChromaStore(tmp_path / "chroma", "test", embed_model="model-a", dimension=3)
    add_vector(store)
    with pytest.raises(EmbeddingMismatchError):
        store.ensure_compatible("model-c", 3)
    assert store.count() == 1


def test_rebuild_clears_and_updates_metadata(tmp_path):
    store = ChromaStore(tmp_path / "chroma", "test", embed_model="model-a", dimension=3)
    add_vector(store)
    store.rebuild()
    store.ensure_compatible("model-b", 4)
    assert store.count() == 0
    assert store.collection.metadata["embed_model"] == "model-b"
    assert store.collection.metadata["dim"] == 4


def test_legacy_collection_without_metadata_detects_dimension(tmp_path):
    legacy = ChromaStore(tmp_path / "chroma", "test")
    add_vector(legacy)
    store = ChromaStore(tmp_path / "chroma", "test", embed_model="model-b", dimension=4)
    with pytest.raises(EmbeddingMismatchError):
        store.ensure_compatible("model-b", 4)
    assert store.count() == 1
