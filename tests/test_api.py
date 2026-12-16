from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.core.config import get_settings
from app.core.llm import LLMError
from app.core.loaders import EmptyDocumentError
from app.core.schema import IngestResult, Retrieved
from app.core.store import ChromaStore


class FakeService:
    def __init__(self) -> None:
        self.settings = replace(
            get_settings(),
            max_upload_mb=1,
            top_k=5,
            min_score=0.35,
            cloud_api_key="",
        )
        self.store = type(
            "Store",
            (),
            {
                "count": lambda self: 1,
                "collection": type(
                    "Collection",
                    (),
                    {"metadata": {"dim": 3, "embed_model": "fake"}},
                )(),
            },
        )()
        self.embedder = type("Embedder", (), {"dimension": 3, "model_name": "fake"})()
        self.removed: list[str] = []
        self.ingested: list[tuple] = []
        self.saved: list[tuple] = []
        self.discarded: list[str] = []
        self.rebuilt = 0
        self.raise_error = False
        self.error_code = "model_missing"
        self.error_message = "模型不存在: qwen2.5:7b"
        self.stream_error = False
        self.stream_unsupported = False
        self.no_citation = False
        self.ingest_error: Exception | None = None

    def list_documents(self):
        return [
            {
                "doc_id": "abc123",
                "file": "a.md",
                "path": "uploads/a.md",
                "file_hash": "1",
                "chunks": 1,
                "exists": True,
            }
        ]

    def save_upload(self, filename, data):
        self.saved.append((filename, data))
        return Path(filename)

    def ingest_file(self, path, copy=True):
        if self.ingest_error is not None:
            raise self.ingest_error
        self.ingested.append((path, copy))
        return IngestResult(source=Path(path).name, chunks=1)

    def discard_upload(self, path, data):
        self.discarded.append(str(path))
        return True

    def remove_document(self, doc_id, delete_file=False):
        self.removed.append(doc_id)
        return doc_id == "abc123"

    def ask(self, question, history=None, top_k=None, min_score=None, stream=False):
        if self.raise_error:
            raise LLMError(self.error_message, self.error_code)
        hit = Retrieved(
            text="片段",
            source="a.md",
            path="uploads/a.md",
            chunk_index=0,
            page=0,
            distance=0.2,
            score=0.8,
        )
        if stream:
            if self.stream_error:

                def broken():
                    yield "部分"
                    raise LLMError("生成中断", "timeout")

                return broken(), [hit]
            if self.stream_unsupported:

                def unsupported():
                    yield "资料未提及。\n\n出处：[1] a.md 第 1 段"

                return unsupported(), [hit]
            return iter(["答", "案"]), [hit]
        if self.no_citation:
            return "答案", [hit]
        return "答案。\n\n出处：[1] a.md 第 1 个片段", [hit]

    def rebuild(self):
        self.rebuilt += 1
        return {"files": 1, "chunks": 1}

    def reconcile(self):
        return {"migrated": 0, "removed": 0, "remaining": 1}

    def apply_settings(self, **changes):
        self.settings = replace(self.settings, **changes)
        return self.settings


@pytest.fixture
def client():
    service = FakeService()
    api_main.app.dependency_overrides[api_main.get_service] = lambda: service
    api_main.app.dependency_overrides[api_main.get_service_unverified] = lambda: service
    with TestClient(api_main.app) as test_client:
        yield test_client, service
    api_main.app.dependency_overrides.clear()
    api_main._service = None


def test_health_ok(client, monkeypatch):
    monkeypatch.setattr(api_main, "list_models", lambda base_url: ["qwen2.5:7b"])
    test_client, _ = client
    payload = test_client.get("/health").json()
    assert payload["status"] == "ok"
    assert payload["ollama"]["model_present"] is True


def test_health_degraded_when_model_missing(client, monkeypatch):
    monkeypatch.setattr(api_main, "list_models", lambda base_url: ["other:1b"])
    test_client, _ = client
    payload = test_client.get("/health").json()
    assert payload["status"] == "degraded"
    assert "model_missing" in payload["reasons"]


def test_health_degraded_when_ollama_down(client, monkeypatch):
    def boom(base_url):
        raise LLMError("down", "ollama_unavailable")

    monkeypatch.setattr(api_main, "list_models", boom)
    test_client, _ = client
    payload = test_client.get("/health").json()
    assert payload["status"] == "degraded"
    assert "ollama_unavailable" in payload["reasons"]


def test_health_cloud_requires_key(client):
    test_client, service = client
    service.settings = replace(service.settings, llm_backend="cloud", cloud_api_key="")
    payload = test_client.get("/health").json()
    assert payload["status"] == "degraded"
    assert "cloud_not_configured" in payload["reasons"]


def test_health_reports_embedding_mismatch_as_degraded(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_EMBED_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("KB_LLM_BACKEND", "ollama")
    store = ChromaStore(tmp_path / "chroma", "documents", embed_model="fake", dimension=3)
    store.add(
        ids=["a"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["内容"],
        metadatas=[
            {"file": "a.md", "path": "a.md", "chunk": 0, "page": 0, "file_hash": "1"}
        ],
    )
    monkeypatch.setattr(api_main, "list_models", lambda base_url: ["qwen2.5:7b"])
    api_main.app.dependency_overrides.clear()
    api_main._service = None
    try:
        with TestClient(api_main.app) as test_client:
            response = test_client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "degraded"
        assert "embedding_dim_mismatch" in payload["reasons"]
    finally:
        api_main._service = None


def test_health_reports_embedding_model_mismatch_as_degraded(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_EMBED_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("KB_LLM_BACKEND", "ollama")
    store = ChromaStore(
        tmp_path / "chroma", "documents", embed_model="same-dim-fake", dimension=1024
    )
    store.add(
        ids=["a"],
        embeddings=[[1.0] * 1024],
        documents=["内容"],
        metadatas=[
            {"file": "a.md", "path": "a.md", "chunk": 0, "page": 0, "file_hash": "1"}
        ],
    )
    monkeypatch.setattr(api_main, "list_models", lambda base_url: ["qwen2.5:7b"])
    api_main.app.dependency_overrides.clear()
    api_main._service = None
    try:
        with TestClient(api_main.app) as test_client:
            response = test_client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "degraded"
        assert "embedding_model_mismatch" in payload["reasons"]
    finally:
        api_main._service = None


def test_upload_document(client):
    test_client, service = client
    response = test_client.post(
        "/documents",
        files={"file": ("考勤?.md", b"# x", "text/markdown")},
    )
    assert response.status_code == 200
    assert response.json()["chunks"] == 1
    assert service.saved[0][0] == "考勤_.md"
    assert service.ingested[0][1] is False


def test_upload_rejects_bad_extension(client):
    test_client, _ = client
    response = test_client.post("/documents", files={"file": ("a.exe", b"x")})
    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_format"


def test_upload_failure_discards_file(client):
    test_client, service = client
    service.ingest_error = EmptyDocumentError("未提取到文本")
    response = test_client.post("/documents", files={"file": ("empty.md", b"")})
    assert response.status_code == 422
    assert response.json()["error"] == "empty_document"
    assert service.discarded


def test_upload_rejects_oversize(client):
    test_client, _ = client
    response = test_client.post(
        "/documents",
        files={"file": ("big.md", b"x" * (1024 * 1024 + 1))},
    )
    assert response.status_code == 413
    assert response.json()["error"] == "payload_too_large"


def test_delete_document(client):
    test_client, service = client
    assert test_client.delete("/documents/abc123").status_code == 200
    missing = test_client.delete("/documents/missing")
    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"
    assert service.removed == ["abc123", "missing"]


def test_chat_returns_citations(client):
    test_client, _ = client
    response = test_client.post("/chat", json={"question": "问题"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"].startswith("答案")
    assert payload["citations"][0]["location"] == "第 1 个片段"
    assert payload["citations"][0]["index"] == 1
    assert payload["context_sources"][0]["index"] == 1


def test_chat_without_citation_falls_back_to_context_sources(client):
    test_client, service = client
    service.no_citation = True
    response = test_client.post("/chat", json={"question": "问题"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "答案"
    assert payload["citations"] == []
    assert payload["context_sources"][0]["file"] == "a.md"


def test_chat_streams_sse(client):
    test_client, _ = client
    response = test_client.post("/chat", json={"question": "问题", "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"delta": "答"' in response.text
    assert '"done": true' in response.text


@pytest.mark.parametrize(
    "code,status",
    [
        ("model_missing", 503),
        ("cloud_unreachable", 503),
        ("cloud_rate_limit", 429),
    ],
)
def test_chat_error_is_mapped(client, code, status):
    test_client, service = client
    service.raise_error = True
    service.error_code = code
    response = test_client.post("/chat", json={"question": "问题"})
    assert response.status_code == status
    assert response.json()["error"] == code


def test_chat_stream_error_includes_done(client):
    test_client, service = client
    service.stream_error = True
    response = test_client.post("/chat", json={"question": "问题", "stream": True})
    assert response.status_code == 200
    assert '"error": "timeout"' in response.text
    assert '"done": true' in response.text


def test_chat_stream_unsupported_drops_citations(client):
    test_client, service = client
    service.stream_unsupported = True
    response = test_client.post("/chat", json={"question": "问题", "stream": True})
    assert response.status_code == 200
    assert '"unsupported": true' in response.text
    assert '"citations": []' in response.text
    assert '"context_sources": []' in response.text
    assert "出处" not in response.text.split('"answer"')[-1]


def test_rebuild_uses_unverified_service(client):
    test_client, service = client
    response = test_client.post("/rebuild")
    assert response.status_code == 200
    assert service.rebuilt == 1


def test_settings_get_and_put(client):
    test_client, _ = client
    assert test_client.get("/settings").json()["max_upload_mb"] == 1
    response = test_client.put("/settings", json={"top_k": 7, "min_score": 0.4})
    assert response.status_code == 200
    assert response.json()["top_k"] == 7


def test_settings_cloud_requires_key(client):
    test_client, _ = client
    response = test_client.put("/settings", json={"llm_backend": "cloud"})
    assert response.status_code == 400
    assert response.json()["error"] == "bad_request"


def test_validation_error_structure(client):
    test_client, _ = client
    response = test_client.post("/chat", json={"question": ""})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_settings_can_clear_cloud_key(client):
    test_client, service = client
    service.settings = replace(
        service.settings, llm_backend="ollama", cloud_api_key="previous-key"
    )

    response = test_client.put(
        "/settings", json={"llm_backend": "ollama", "cloud_api_key": ""}
    )

    assert response.status_code == 200
    assert response.json()["cloud_enabled"] is False
    assert service.settings.cloud_api_key == ""
