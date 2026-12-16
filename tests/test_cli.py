import json

import pytest

from app import cli
from app.core.schema import Retrieved


class FakeService:
    def __init__(self) -> None:
        self.removed: list[str] = []

    def ask(self, question, top_k=None, min_score=None, stream=False):
        hit = Retrieved(
            text="片段",
            source="a.md",
            path="uploads/a.md",
            chunk_index=0,
            page=0,
            distance=0.2,
            score=0.8,
        )
        return "答案。\n\n出处：[1] a.md 第 1 个片段", [hit]

    def list_documents(self):
        return [
            {
                "doc_id": "abcdef1234567890",
                "file": "a.md",
                "path": "uploads/a.md",
                "file_hash": "1",
                "chunks": 2,
                "exists": True,
            }
        ]

    def ingest_file(self, path, copy=True):
        from app.core.schema import IngestResult

        return IngestResult(source="a.md", chunks=2)

    def remove_document(self, doc_id, delete_file=False):
        self.removed.append(doc_id)
        return doc_id == "abcdef1234567890"


def test_query_json(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_service", lambda verify=True: FakeService())
    code = cli.main(["query", "问题", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"].startswith("答案")
    assert payload["citations"][0]["file"] == "a.md"
    assert payload["citations"][0]["page"] == 0
    assert payload["context_sources"][0]["file"] == "a.md"


def test_list_plain(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_service", lambda verify=True: FakeService())
    assert cli.main(["list"]) == 0
    output = capsys.readouterr().out
    assert "a.md" in output
    assert "存在" in output
    assert "abcdef1234567890" in output


def test_remove_accepts_unique_prefix(monkeypatch, capsys):
    service = FakeService()
    monkeypatch.setattr(cli, "build_service", lambda verify=True: service)
    assert cli.main(["remove", "abcdef"]) == 0
    assert service.removed == ["abcdef1234567890"]
    assert "已删除" in capsys.readouterr().out


class FailingService(FakeService):
    def ingest_file(self, path, copy=True):
        raise FileNotFoundError(path)


def test_ingest_business_error_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_service", lambda verify=True: FailingService())
    assert cli.main(["ingest", "missing.md"]) == 2
    captured = capsys.readouterr()
    assert "错误:" in captured.err
    assert "missing.md" in captured.err


def test_query_rejects_zero_top_k():
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["query", "问题", "--top-k", "0"])
    assert excinfo.value.code == 2
