import hashlib

import pytest

from app.api.service import KnowledgeBaseService
from app.core.store import EmbeddingMismatchError


class FakeEmbedder:
    dimension = 3
    model_name = "fake"

    def encode(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def encode_query(self, question: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeEmbedder4(FakeEmbedder):
    dimension = 4
    model_name = "fake-4d"

    def encode(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def encode_query(self, question: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class FailingEmbedder(FakeEmbedder):
    def encode(self, texts):
        raise RuntimeError("embedding failed")


def make_service(tmp_path, monkeypatch) -> KnowledgeBaseService:
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    return KnowledgeBaseService(embedder=FakeEmbedder())


def test_ingest_copies_to_uploads_and_uses_relative_path(tmp_path, monkeypatch):
    source = tmp_path / "src" / "a.md"
    source.parent.mkdir()
    source.write_text("第一段内容。第二段内容。", encoding="utf-8")

    service = make_service(tmp_path, monkeypatch)
    result = service.ingest_file(source)
    assert result.chunks >= 1
    assert result.skipped is False

    copied = tmp_path / "uploads" / "a.md"
    assert copied.exists()

    documents = service.list_documents()
    assert len(documents) == 1
    document = documents[0]
    assert document["path"] == "uploads/a.md"
    assert document["doc_id"] == hashlib.md5("uploads/a.md".encode("utf-8")).hexdigest()
    assert document["exists"] is True

    again = service.ingest_file(source)
    assert again.skipped is True


def test_reconcile_removes_missing_files(tmp_path, monkeypatch):
    source = tmp_path / "a.md"
    source.write_text("内容", encoding="utf-8")
    service = make_service(tmp_path, monkeypatch)
    service.ingest_file(source)

    (tmp_path / "uploads" / "a.md").unlink()
    result = service.reconcile()
    assert result["removed"] == 1
    assert service.store.count() == 0


def test_rebuild_reingests_uploads(tmp_path, monkeypatch):
    for name in ("a.md", "b.md"):
        path = tmp_path / name
        path.write_text(f"{name} 内容", encoding="utf-8")
    service = make_service(tmp_path, monkeypatch)
    service.ingest_file(tmp_path / "a.md")
    service.ingest_file(tmp_path / "b.md")

    result = service.rebuild()
    assert result["files"] == 2
    assert result["chunks"] >= 2
    assert service.store.count() >= 2


def test_reconcile_migrates_legacy_metadata(tmp_path, monkeypatch):
    legacy = tmp_path / "docs" / "legacy.md"
    legacy.parent.mkdir()
    legacy.write_text("旧数据", encoding="utf-8")

    service = make_service(tmp_path, monkeypatch)
    service.store.add(
        ids=["legacy-0"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["旧数据"],
        metadatas=[
            {
                "file": "legacy.md",
                "path": str(legacy),
                "chunk": 0,
                "page": 0,
                "file_hash": "legacy",
            }
        ],
    )

    result = service.reconcile()
    assert result["migrated"] == 1
    _, metas = service.store.all_records()
    assert metas[0]["doc_id"] == hashlib.md5("docs/legacy.md".encode("utf-8")).hexdigest()
    assert metas[0]["path"] == "docs/legacy.md"


def test_remove_document_keeps_file_by_default(tmp_path, monkeypatch):
    source = tmp_path / "a.md"
    source.write_text("内容", encoding="utf-8")
    service = make_service(tmp_path, monkeypatch)
    service.ingest_file(source)

    doc_id = service.list_documents()[0]["doc_id"]
    assert service.remove_document(doc_id) is True
    assert service.store.count() == 0
    assert (tmp_path / "uploads" / "a.md").exists()


def test_rebuild_recovers_from_embedding_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    source = tmp_path / "a.md"
    source.write_text("内容", encoding="utf-8")
    first = KnowledgeBaseService(embedder=FakeEmbedder())
    first.ingest_file(source)

    with pytest.raises(EmbeddingMismatchError):
        KnowledgeBaseService(embedder=FakeEmbedder4())

    rebuild_service = KnowledgeBaseService(embedder=FakeEmbedder4(), verify=False)
    result = rebuild_service.rebuild()
    assert result["files"] == 1
    assert rebuild_service.store.collection.metadata["embed_model"] == "fake-4d"
    assert rebuild_service.store.collection.metadata["dim"] == 4

    KnowledgeBaseService(embedder=FakeEmbedder4())


def test_rebuild_skips_bad_file_and_reports(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    good = tmp_path / "good.md"
    good.write_text("正常内容", encoding="utf-8")
    service.ingest_file(good)
    (tmp_path / "uploads" / "bad.md").write_bytes(b"")

    result = service.rebuild()
    assert result["files"] == 2
    assert result["indexed"] == 1
    assert len(result["errors"]) == 1
    assert result["errors"][0]["file"] == "bad.md"
    assert service.store.count() >= 1


def test_discard_upload_removes_unindexed_file(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    data = b"not indexed yet"
    target = service.save_upload("temp.md", data)
    assert target.exists()
    assert service.discard_upload(target, data) is True
    assert not target.exists()


def test_ingest_failure_keeps_existing_index(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    source = tmp_path / "direct.md"
    source.write_text("旧内容", encoding="utf-8")
    service.ingest_file(source, copy=False)
    before_count = service.store.count()
    before = service.list_documents()[0]

    source.write_text("更新后的内容", encoding="utf-8")
    service.embedder = FailingEmbedder()
    with pytest.raises(RuntimeError, match="embedding failed"):
        service.ingest_file(source, copy=False)

    assert service.store.count() == before_count
    assert service.list_documents()[0]["file_hash"] == before["file_hash"]


def test_rebuild_failure_keeps_existing_index(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    source = tmp_path / "a.md"
    source.write_text("第一版内容", encoding="utf-8")
    service.ingest_file(source)
    before_count = service.store.count()

    (tmp_path / "uploads" / "a.md").write_text("第二版内容", encoding="utf-8")
    service.embedder = FailingEmbedder()
    result = service.rebuild()

    assert result["indexed"] == 0
    assert result["errors"]
    assert service.store.count() == before_count


def test_reingest_replaces_old_chunks(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    upload_path = tmp_path / "uploads" / "direct.md"
    upload_path.parent.mkdir(parents=True, exist_ok=True)
    upload_path.write_text("第一版内容", encoding="utf-8")
    service.ingest_file(upload_path, copy=False)

    upload_path.write_text("第二版内容", encoding="utf-8")
    result = service.ingest_file(upload_path, copy=False)

    assert result.skipped is False
    assert service.store.count() == result.chunks
    documents = service.list_documents()
    assert len(documents) == 1
    assert documents[0]["file_hash"] == hashlib.md5(upload_path.read_bytes()).hexdigest()
